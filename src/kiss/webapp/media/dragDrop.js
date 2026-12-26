// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Drag and drop of the things of the app, and the reading of what any
// drag brings to a drop.  main.js names what is dragged (a file or a
// folder of the Explorer, a file of Source Control, a picture of a
// transcript, a file link, the tab of an open file) and decides what
// a drop does with it; this file knows the browser's side of it:
//
//   KissDrag.start(ev, items, label)   in a `dragstart`: the drag
//                                      carries `items`
//   KissDrag.dragged()                 the items of the drag that began
//                                      in this window; null without one
//   KissDrag.carries(dataTransfer)     in a `dragover`: 'items', 'files',
//                                      'links', or '' for a drag the
//                                      page leaves to the browser
//   KissDrag.read(dataTransfer)        in a `drop`: {items, files,
//                                      folders, urls}
//   KissDrag.filesIn(folder, most)     the files of a dropped folder
//                                      of the user's computer
//   KissDrag.watch(doc, onChange)      onChange(kind) when such a drag
//                                      comes over the window and when
//                                      it is over
//
// An item is a plain object:
//
//   {kind: 'path', path, name, dir, machine, workDir, tabId}
//       a file or a folder of a machine the daemon reaches; `dir` is
//       true for a folder, false for a file and null where the page
//       does not know (a file link)
//   {kind: 'media', url, name}
//       a picture the page shows, at `url` (data:, blob: or an address
//       of the daemon), under the name of its file
//
// The items stay in this window's memory: the drag's data holds only
// the number of the drag (under TYPE), which a drop in this window
// matches.  A page of another site can put any text under any type, so
// a path that came with the data would be a path somebody else chose:
// a drop takes none from there.  What a drag from another window does
// bring is what the browser itself vouches for: its files, and the
// addresses of the pictures and links dragged.  Every drag of a file
// or a folder also carries its path as plain text, which any text
// field, of this page or of another program, takes as typed.

(function (global) {
  'use strict';

  // The type whose presence says the drag began in a page of the app.
  const TYPE = 'application/x-kiss-items';
  // How long after the last `dragover` a drag from outside the window
  // counts as gone: one that is cancelled, or that leaves the window,
  // tells the page nothing.  Browsers repeat `dragover` every 50 to
  // 350 ms while the pointer is over the page.
  const GONE_MS = 1000;

  // The drag that began in this window: {id, items}; null without one.
  // An id starts with this window's own random token: a drag that
  // began in another window (a frame, whose count of drags starts at 1
  // too) never matches one left here by an element taken out of the
  // page, which ends its drag untold.
  let current = null;
  let serial = 0;
  const OWN = 'drag-' + Math.random().toString(36).slice(2) + '-';

  /** The text a text field takes for *item*: the path of its file. */
  function textOf(item) {
    return item.path || '';
  }

  /**
   * Show *label* under the pointer in place of the picture the browser
   * makes of the dragged element: a pill that names what is dragged
   * ("notes.txt", "3 items").  The pill must be in the page when the
   * drag starts and is taken out right after.
   *
   * @param {DragEvent} ev The `dragstart`.
   * @param {string} label What the pill says.
   */
  function showLabel(ev, label) {
    const doc = ev.target.ownerDocument;
    const pill = doc.createElement('div');
    pill.className = 'kiss-drag-label';
    pill.textContent = label;
    doc.body.appendChild(pill);
    ev.dataTransfer.setDragImage(pill, -12, -12);
    setTimeout(() => pill.remove(), 0);
  }

  /**
   * A thing of the app starts to be dragged: the drag carries *items*.
   * The browser's own data of the dragged element (the address and the
   * bytes of a picture) stay in the drag, for a drop outside this
   * window.
   *
   * @param {DragEvent} ev The `dragstart`.
   * @param {Array<Object>} items What is dragged.
   * @param {string} [label] What to show under the pointer instead of
   *     the dragged element.
   */
  function start(ev, items, label) {
    const data = ev.dataTransfer;
    current = {id: OWN + ++serial, items};
    // Firefox drags nothing that carries no data.
    data.setData(TYPE, current.id);
    const text = items.map(textOf).filter(Boolean).join('\n');
    if (text) data.setData('text/plain', text);
    data.effectAllowed = 'copyMove';
    if (label) showLabel(ev, label);
  }

  /**
   * @returns {?Array<Object>} The items of the drag that began in this
   *     window; null when none is under way.
   */
  function dragged() {
    return current ? current.items : null;
  }

  /**
   * The types of the data of a drag.  `types` is an array in most
   * browsers and a DOMStringList in older Firefox.
   */
  function typesOf(data) {
    return Array.from((data && data.types) || []);
  }

  /** The items of *data* that are files, as the browser lists them. */
  function fileItems(data) {
    return Array.from((data && data.items) || []).filter(
      item => item.kind === 'file',
    );
  }

  /**
   * What the drag over the page carries, read from the types of its
   * data alone (a `dragover` may read no more): 'items' for things of
   * this window, 'files' for files, 'links' for the address of a
   * picture or a link of a page; '' for a drag that carries text only,
   * which the browser itself drops into a text field.  Chromium at
   * times leaves 'Files' out of the types of a drag whose items are
   * files.
   *
   * @param {DataTransfer} data The data of the drag.
   * @returns {string}
   */
  function carries(data) {
    const types = typesOf(data);
    if (current && types.includes(TYPE)) return 'items';
    if (types.includes('Files') || fileItems(data).length) return 'files';
    return types.includes('text/uri-list') ? 'links' : '';
  }

  /**
   * The files a drop brings and the folders among them, which hold no
   * bytes of their own: a folder comes as the entry the browser has
   * for it (a FileSystemDirectoryEntry: its `name`, and what a page
   * may list of it, filesIn).  `files` lists the items of kind 'file',
   * in their order; the two are read side by side, for a browser may
   * leave either short: a dropped folder is an item whose entry is a
   * directory (which `files` lists as a file that cannot be read), and
   * an item may give no file.
   *
   * @param {DataTransfer} data The data of the drop.
   * @returns {{files: Array<File>, folders: Array<Object>}}
   */
  function carriedFiles(data) {
    const files = [];
    const folders = [];
    const listed = Array.from(data.files || []);
    const items = fileItems(data);
    for (let i = 0; i < Math.max(items.length, listed.length); i++) {
      const item = items[i];
      const entry =
        item && item.webkitGetAsEntry ? item.webkitGetAsEntry() : null;
      const file = listed[i] || item.getAsFile();
      if (entry && entry.isDirectory) folders.push(entry);
      else if (file) files.push(file);
    }
    return {files, folders};
  }

  /**
   * Every entry of the folder *folder* (a FileSystemDirectoryEntry).
   * A browser hands them out in batches, the last one empty.
   */
  function entriesOf(folder) {
    const reader = folder.createReader();
    const all = [];
    return new Promise((resolve, reject) => {
      const take = batch => {
        if (!batch.length) {
          resolve(all);
          return;
        }
        all.push(...batch);
        reader.readEntries(take, reject);
      };
      reader.readEntries(take, reject);
    });
  }

  /** The file of the file entry *entry* (a FileSystemFileEntry). */
  function fileOf(entry) {
    return new Promise((resolve, reject) => entry.file(resolve, reject));
  }

  /**
   * The files of a dropped folder of the user's computer and of the
   * folders in it, each with its path from the folder's own name down
   * ("photos/2024/a.png"), the nearer ones first.
   *
   * @param {Object} folder The folder, as `read` gives it.
   * @param {number} most How many files to read at most.
   * @returns {Promise<{files: Array<{file: File, path: string}>,
   *     more: boolean}>} `more`: the folder holds more than *most*
   *     files, of which `files` are the first.  Rejects for a folder
   *     the browser cannot read.
   */
  async function filesIn(folder, most) {
    const files = [];
    const todo = [{entry: folder, path: folder.name}];
    while (todo.length) {
      const {entry, path} = todo.shift();
      if (entry.isDirectory) {
        for (const child of await entriesOf(entry)) {
          todo.push({entry: child, path: path + '/' + child.name});
        }
      } else if (files.length < most) {
        files.push({file: await fileOf(entry), path});
      } else {
        return {files, more: true};
      }
    }
    return {files, more: false};
  }

  /** Whether *url* says where it leads by itself (`https:`, `data:`). */
  function isAbsoluteUrl(url) {
    return /^[a-z][a-z0-9+.-]*:/i.test(url || '');
  }

  /**
   * The addresses a drop brings.  A picture, a video or a sound dragged
   * from a page comes with its markup, which names its address (the
   * address list of a picture inside a link holds the link's instead):
   * that one address, `media` true.  Anything else is the addresses of
   * the list, a link's among them.
   *
   * @param {DataTransfer} data The data of the drop.
   * @returns {Array<{url: string, media: boolean}>}
   */
  function carriedUrls(data) {
    const markup = data.getData('text/html');
    if (markup) {
      // A parsed document loads nothing and runs nothing.
      const doc = new global.DOMParser().parseFromString(markup, 'text/html');
      const media = doc.querySelector(
        'img[src], video[src], audio[src], source[src]',
      );
      const src = media ? media.getAttribute('src') : '';
      if (isAbsoluteUrl(src)) return [{url: src, media: true}];
    }
    return data
      .getData('text/uri-list')
      .split(/\r?\n/)
      .map(line => line.trim())
      .filter(line => line && line[0] !== '#')
      .map(url => ({url, media: false}));
  }

  /**
   * What a drop brings, read while the `drop` is dispatched (the
   * browser hides the data of a drag once its handler returns): the
   * things of this window, else the files and the folders, else the
   * addresses.  The picture dragged out of another browser is at times
   * listed as a file without bytes; its address then says more.
   *
   * @param {DataTransfer} data The data of the drop.
   * @returns {{items: Array<Object>, files: Array<File>,
   *     folders: Array<Object>, urls: Array<{url: string,
   *     media: boolean}>}} What it carries; a list is empty when it
   *     carries none of the kind.  A folder is the browser's entry of
   *     it: its `name`, and its files through `filesIn`.
   */
  function read(data) {
    const brought = {items: [], files: [], folders: [], urls: []};
    if (current && data.getData(TYPE) === current.id) {
      brought.items = current.items;
      return brought;
    }
    const {files, folders} = carriedFiles(data);
    const urls = carriedUrls(data);
    if (folders.length || files.some(file => file.size) || !urls.length) {
      brought.files = files;
      brought.folders = folders;
    } else {
      brought.urls = urls;
    }
    return brought;
  }

  // What the page was last told of the drag over its window (watch),
  // and how many of its elements the drag has entered and not left.
  const over = {kind: '', timer: 0, onChange: null, entered: 0};

  /**
   * The drag over the window carries *kind* now ('' for none): the
   * page is told when that changes.  A drag that says nothing more for
   * GONE_MS is gone.
   */
  function setOver(kind) {
    clearTimeout(over.timer);
    if (!kind) over.entered = 0;
    if (kind) over.timer = setTimeout(setOver, GONE_MS, '');
    if (kind === over.kind) return;
    over.kind = kind;
    over.onChange(kind);
  }

  /** A drag comes over an element of the page, or is over it. */
  function onDragOverPage(ev) {
    const kind = carries(ev.dataTransfer);
    if (kind) setOver(kind);
  }

  /** A drag comes over an element of the page. */
  function onDragEnterPage(ev) {
    over.entered++;
    onDragOverPage(ev);
  }

  /**
   * A drag leaves an element of the page.  The element it enters has
   * had its `dragenter` by now: none left entered, it is over nothing
   * of the page, it left the window, and is gone at once (the
   * `relatedTarget` is no sign of it: null when the window is left,
   * and a browser may leave it null within the page too).
   */
  function onDragLeavePage() {
    over.entered--;
    if (over.entered <= 0) setOver('');
  }

  /** What was dragged over the page was dropped in it. */
  function onDropInPage() {
    setOver('');
  }

  /** The drag that began in this window is over, wherever it ended. */
  function onDragEnd() {
    current = null;
    setOver('');
  }

  /**
   * Tell the page what is dragged over its window.  *onChange* is
   * called with what `carries` says of the drag when a drag the page
   * takes comes over the window, a drag of this window at its start,
   * and with '' when it is over: dropped, ended, out of the window, or
   * gone for GONE_MS.
   * The listeners run before the page's own (capture), so a drop zone
   * finds the page told.
   *
   * @param {Document} doc The page's document.
   * @param {function(string): void} onChange Told the kind.
   */
  function watch(doc, onChange) {
    over.onChange = onChange;
    doc.addEventListener('dragstart', onDragStartInPage);
    doc.addEventListener('dragenter', onDragEnterPage, true);
    doc.addEventListener('dragover', onDragOverPage, true);
    doc.addEventListener('dragleave', onDragLeavePage, true);
    doc.addEventListener('drop', onDropInPage, true);
    doc.addEventListener('dragend', onDragEnd, true);
  }

  /**
   * A drag began in the page.  Its `dragstart` has run the listeners
   * of the dragged element by now (this one is the document's, in the
   * bubbling phase): one of them made it a drag of the app's things,
   * or none did and a drag left over from before is forgotten (a
   * dragged element taken out of the page ends its drag untold).
   */
  function onDragStartInPage(ev) {
    if (typesOf(ev.dataTransfer).includes(TYPE)) setOver('items');
    else current = null;
  }

  global.KissDrag = {TYPE, start, dragged, carries, read, filesIn, watch};
})(typeof window !== 'undefined' ? window : globalThis);

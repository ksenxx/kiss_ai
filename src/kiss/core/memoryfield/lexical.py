# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Words, term ids and statement BM25 for the keyword side of the memory index.

The index keeps its pages in an SQLite FTS5 table with the tokenizer
``porter unicode61``.  This module holds the plain computation around that
table:

* :func:`tokens` and :func:`query_words` cut a text into words and drop the
  stop words of a query, and :func:`folded` is the text of those words that
  the table is given for a page;
* :func:`term_ids` gives every word a 32-bit id that is the same for all the
  words FTS5 indexes as one term (``run``, ``runs`` and ``running``);
* :func:`encode_terms` packs the terms of a page and of each of its
  statements into one blob, and :func:`page_term_ids` reads the page's back;
* :func:`best_statement_bm25` scores the best statement of each page of a
  shortlist from those blobs, with FTS5's formula and the statistics of the
  shortlist alone;
* :func:`plan` picks the query words a large index is searched for.

A word is a run of letters and digits of the text composed to NFC, less the
21 letters that were combining marks in Unicode 6.1, the version FTS5's
tokenizer knows, and at which it cuts.  FTS5 cuts raw text elsewhere all the
same: it keeps a private-use character and a character that Unicode 6.1
does not define inside a token, and it drops a combining accent and goes on
with the token.  So the table is given the words cut here (:func:`folded`)
instead of the raw text, and FTS5 indexes each of them as one token: a word
of a query finds in the table the pages that are counted for its term id.
"""

import re
import sqlite3
import struct
import threading
import unicodedata
import zlib
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from functools import cache
from itertools import accumulate, batched

import numpy as np

from kiss.core.locked import locked_call

STOP_WORDS = frozenset(
    "a an and are as at be but by for from has have he her his i if in into is it its me my of on "
    "or our she so that the their them they this to was we were what when where which who whom "
    "why will with you your did do does how am been being had not no can could would should "
    "there than then these those about after before between during over under again further".split()
)

# Budgets of one query on a large index (:func:`plan`): the pages that may be
# scored and the posting-list entries that may be walked.
GATE_BUDGET = 20_000
SCORING_BUDGET = 1_000_000

# Words whose term id is remembered; the cache is emptied when it holds more.
CACHE_WORDS = 1_000_000

# Unseen words go to the scratch table this many at a time.  FTS5 doubles its hash of
# pending terms at 512 terms and never shrinks it, and every later call pays for its
# size: after 10,000 words at once, 119 µs for one new word instead of 35 µs.
_BATCH_WORDS = 256

# FTS5's BM25 constants.
_K1 = 1.2
_B = 0.75

# Letters and digits, less the 21 that FTS5 (Unicode 6.1) cuts at as at the combining marks
# they were then: the New Tai Lue vowel signs and tone marks and two Vedic signs.
_WORD_RE = re.compile(r"[^\W_\u19b0-\u19c0\u19c8\u19c9\u1cf2\u1cf3]+")
# The same cut for text of ASCII alone, as a byte translation: capitals to small
# letters, every other character that is neither a letter nor a digit to a space.
_ASCII_WORDS = bytes.maketrans(
    bytes(range(128)),
    "".join(chr(code).lower() if chr(code).isalnum() else " " for code in range(128)).encode(),
)

# Guards the scratch table and the cache of ids.  Reentrant for ``locked_call``:
# the memory tools run on task threads, which a Stop can interrupt anywhere.
_LOCK = threading.RLock()
_IDS: dict[str, int] = {}


def tokens(text: str) -> list[str]:
    """Return the lowercase words of *text* in order, repeats kept.

    A word is a run of letters and digits (``[^\\W_]+``, less 21 letters
    at which FTS5 cuts) of the text composed to NFC: ``e`` and a combining
    acute accent are the letter ``é`` however the text spells it, and an
    accent that composes with no letter ends a word.  A word is lowercased
    after the cut: ``İ`` becomes ``i`` and a combining dot, which stay
    inside the word, as they are one token for FTS5.

    Args:
        text: Any text.
    """
    if text.isascii():  # most text, and five times faster than the pattern
        return text.encode().translate(_ASCII_WORDS).decode().split()
    return list(map(str.lower, _WORD_RE.findall(unicodedata.normalize("NFC", text))))


def folded(text: str) -> str:
    """Return *text* reduced to its words (:func:`tokens`) and the spaces between them.

    This is what the index's FTS5 table is given in place of *text*, so
    that FTS5 indexes the words this module cuts.  Text of ASCII alone
    keeps its length, each character outside a word a space: FTS5 finds
    in it the tokens of *text* at the same places.  Other text becomes
    its words with one space between two.

    Args:
        text: Any text.
    """
    if text.isascii():
        return text.encode().translate(_ASCII_WORDS).decode()
    return " ".join(tokens(text))


def query_words(text: str) -> list[str]:
    """Return the distinct words of *text* that are not stop words, in order of first use.

    Args:
        text: A search query.
    """
    return [word for word in dict.fromkeys(tokens(text)) if word not in STOP_WORDS]


@cache
def _scratch() -> sqlite3.Connection:
    """Open the in-memory FTS5 table that tokenizes words (once; lock held)."""
    conn = sqlite3.connect(":memory:", autocommit=False, check_same_thread=False)
    conn.execute("CREATE VIRTUAL TABLE q USING fts5(body, tokenize='porter unicode61')")
    conn.execute("CREATE VIRTUAL TABLE qv USING fts5vocab(q, instance)")
    conn.commit()
    return conn


def _learn(words: set[str]) -> None:
    """Cache the id of each of *words*: FTS5 tokenizes them, one row per word (lock held)."""
    conn = _scratch()
    conn.rollback()  # rows of an earlier call that ended before its own rollback
    for batch in batched(words, _BATCH_WORDS):
        conn.executemany("INSERT INTO q(rowid, body) VALUES (?, ?)", enumerate(batch))
        first = dict(conn.execute("SELECT doc, term FROM qv WHERE offset = 0"))
        conn.rollback()
        for row, word in enumerate(batch):
            _IDS[word] = zlib.crc32(first.get(row, word).encode())


def _ids(words: Sequence[str]) -> list[int]:
    """Return the term id of each of *words* (lock held)."""
    try:
        return [_IDS[word] for word in words]
    except KeyError:  # some of the words are new
        _learn(set(words).difference(_IDS))
    ids = [_IDS[word] for word in words]
    if len(_IDS) > CACHE_WORDS:
        _IDS.clear()
    return ids


def term_ids(words: Sequence[str]) -> list[int]:
    """Return the term id of each word: ``zlib.crc32`` of the token FTS5 indexes it as.

    FTS5 itself (``porter unicode61``) tokenizes the words, so words that
    it stems or folds to one term share an id.  A word FTS5 splits takes
    its first token; a word without a token takes the ``crc32`` of the word.
    Ids are remembered for :data:`CACHE_WORDS` words.  Safe to call from
    several threads.

    Args:
        words: Words as :func:`tokens` returns them; any case.

    Returns:
        One id in ``0 .. 2**32 - 1`` per word, in order.
    """
    return locked_call(_LOCK, _ids, words)


def encode_terms(title: str, body: str, statements: Sequence[str]) -> bytes:
    """Return the terms blob of a page: its terms and those of each of its statements.

    Little-endian, without a version, self-delimiting::

        uint32 p                number of distinct term ids of title + body
        uint32 ids[p]           sorted ascending
        uint32 m                number of statements
        uint32 length[m]        tokens in (title + statement i), stop words included
        uint32 count[m]         distinct terms of (title + statement i)
        uint32 term[sum(count)] term ids, statement by statement, ascending within one
        uint16 tf[sum(count)]   occurrences of each, capped at 65535

    Args:
        title: The page title.
        body: The page body.
        statements: The plain text of each statement of the page; may be empty.
    """
    heading = term_ids(tokens(title))
    page = sorted(set(heading + term_ids(tokens(body))))
    lengths: list[int] = []
    counts: list[int] = []
    terms: list[int] = []
    tfs: list[int] = []
    for statement in statements:
        ids = heading + term_ids(tokens(statement))
        tally = Counter(ids)
        ordered = sorted(tally)
        lengths.append(len(ids))
        counts.append(len(ordered))
        terms += ordered
        tfs += [min(tally[term], 65535) for term in ordered]
    return struct.pack(
        f"<{2 + len(page) + 2 * len(lengths) + len(terms)}I{len(tfs)}H",
        len(page),
        *page,
        len(lengths),
        *lengths,
        *counts,
        *terms,
        *tfs,
    )


def page_term_ids(blob: bytes) -> np.ndarray:
    """Return the sorted distinct term ids (uint32) of a page's title and body.

    Args:
        blob: The page's terms blob, from :func:`encode_terms`.
    """
    return np.frombuffer(blob, dtype="<u4", count=int.from_bytes(blob[:4], "little"), offset=4)


def best_statement_bm25(blobs: Sequence[bytes], query_ids: Sequence[int]) -> np.ndarray:
    """Return, per blob, the best BM25 of its statements for the query.

    The score is the one FTS5's ``bm25()`` gives in a table that holds one
    row ``(title, statement)`` per statement of the blobs and is asked for
    the query words joined by ``OR``: the statistics are those of the blobs
    passed, not of the whole memory.  An id listed twice counts twice, as
    two query words with one stem do in FTS5.

    Args:
        blobs: The terms blobs of the pages of a shortlist.
        query_ids: The term ids of the query words.

    Returns:
        One float64 per blob; 0.0 for a page without a statement or a match.
    """
    best = np.zeros(len(blobs))
    statements: list[int] = []
    lengths: list[bytes] = []
    counts: list[bytes] = []
    terms: list[bytes] = []
    tfs: list[bytes] = []
    for blob in blobs:
        start = 8 + 4 * int.from_bytes(blob[:4], "little")  # past the page's ids
        m = int.from_bytes(blob[start - 4 : start], "little")
        term_start = start + 8 * m
        tf_start = term_start + (len(blob) - term_start) // 6 * 4
        statements.append(m)
        lengths.append(blob[start : start + 4 * m])
        counts.append(blob[start + 4 * m : term_start])
        terms.append(blob[term_start:tf_start])
        tfs.append(blob[tf_start:])
    length = np.frombuffer(b"".join(lengths), dtype="<u4")
    ids, repeats = np.unique(np.asarray(query_ids, dtype=np.uint32), return_counts=True)
    if not len(length) or not len(ids):
        return best
    term = np.frombuffer(b"".join(terms), dtype="<u4")
    hit = np.flatnonzero(np.isin(term, ids))  # the stored terms that are query ids
    slot = np.searchsorted(ids, term[hit])  # which query id each of them is
    ends = np.cumsum(np.frombuffer(b"".join(counts), dtype="<u4"))
    owner = np.searchsorted(ends, hit, side="right")  # the statement that holds each
    held = np.bincount(slot, minlength=len(ids))  # statements that hold each query id
    idf = np.log((len(length) - held + 0.5) / (held + 0.5))
    idf[idf <= 0] = 1e-6
    tf = np.frombuffer(b"".join(tfs), dtype="<u2")[hit]
    norm = _K1 * (1 - _B + _B * length[owner] / length.mean())
    share = (repeats * idf)[slot] * (tf * (_K1 + 1) / (tf + norm))
    score = np.bincount(owner, weights=share, minlength=len(length))
    np.maximum.at(best, np.repeat(np.arange(len(blobs)), statements), score)
    return best


def _quoted(word: str) -> str:
    """Return *word* as an FTS5 string."""
    return '"' + word.replace('"', '""') + '"'


def _any(words: Sequence[str]) -> str:
    """Return the FTS5 MATCH expression for the rows that hold any of *words*."""
    return " OR ".join(map(_quoted, words))


def plan(words: Sequence[str], pages: Sequence[int]) -> tuple[str, str, bool]:
    """Return a query's FTS5 MATCH expressions ``(scoring, gate)`` and whether the gate is bounded.

    The caller scores the pages that match ``gate`` by the words of
    ``scoring``.  Words that no page holds are dropped (unless that drops
    them all) and the rest taken from the rarest up: the gate words while
    their pages sum to at most :data:`GATE_BUDGET`, the scoring words while
    they sum to at most :data:`SCORING_BUDGET`, and never fewer scoring
    words than gate words.  On a small index every word fits both budgets,
    and both expressions are the ``OR`` of all the words.

    When even the rarest word is over the gate budget, the counts bound no
    gate.  If the scoring budget holds two words or more, the gate is the
    two rarest together (``AND``): the caller has to count the pages that
    hold both, and to gate by them only when they are within the budget.
    If it holds one word, that word has no gate (``""``): it is still the
    scoring word, for the pages the caller has from elsewhere, and the
    query proposes no page by its words.  If it holds none, the rarest
    word alone being in more pages than the scoring budget, both
    expressions are empty and no page gets a keyword score: the walk of
    such a word's list costs more than its score is worth.  The
    statements of a search's candidates are scored by their words all the
    same (:func:`best_statement_bm25`), from the candidates' own counts
    and no list.

    Args:
        words: The query's words, as from :func:`query_words`.
        pages: For each word, the number of pages that hold its term.

    Returns:
        ``(scoring, gate, bounded)``, where ``bounded`` says that at most
        :data:`GATE_BUDGET` pages match the gate, by the counts given;
        ``("", "", False)`` for a query without words and for one whose
        rarest word is over the scoring budget.
    """
    held = dict(zip(words, pages, strict=True))
    if not held:
        return "", "", False
    rare = sorted([word for word in words if held[word]] or words, key=held.__getitem__)
    totals = list(accumulate(map(held.__getitem__, rare)))
    gate = bisect_right(totals, GATE_BUDGET)
    scoring = max(gate, bisect_right(totals, SCORING_BUDGET))
    if gate:
        return _any(rare[:scoring]), _any(rare[:gate]), True
    if scoring < 2:  # no word, or one alone: no pair to gate by
        return _any(rare[:scoring]), "", False
    return _any(rare[:scoring]), f"{_quoted(rare[0])} AND {_quoted(rare[1])}", False

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the keyword side of the memory index.

Words and query words, term ids, the terms blob of a page, the BM25 of each
page's best statement and the query plan, all through the public functions
of :mod:`kiss.core.memoryfield.lexical`.  SQLite FTS5 is the reference: the
term ids are checked against the tokens a real ``porter unicode61`` table
indexes, the statement scores against its ``bm25()``, and the plan's
expressions are run against one.
"""

import sqlite3
import struct
import sys
import threading
import zlib
from contextlib import closing

import numpy as np
import pytest

from kiss.core.memoryfield import lexical
from kiss.core.memoryfield.lexical import (
    GATE_BUDGET,
    SCORING_BUDGET,
    STOP_WORDS,
    best_statement_bm25,
    encode_terms,
    folded,
    page_term_ids,
    plan,
    query_words,
    term_ids,
    tokens,
)

Page = tuple[str, str, list[str]]
"""A page as :func:`encode_terms` takes it: title, body, statements."""

TRAINING: Page = (
    "Running log",
    "Notes on training runs.",
    [
        "I run every morning; running clears my head and the runs get longer.",
        "The marathon is in 2026: 42 km, and 42 is a lot of km to run.",
        "This is what it is, and that was that.",
    ],
)
TRAVEL: Page = (
    "Zürich trip",
    "Cafés and museums.",
    [
        "We sat in the Café Odeon in Zürich, a naïve plan for a rainy day.",
        "Résumé of day 2: three cafés, one museum, no run.",
    ],
)
RUSSIAN: Page = (
    "Москва",
    "Заметки о городе.",
    ["Москва — столица России.", "В городе много музеев и кафе, а Москва растёт."],
)
JAPANESE: Page = (
    "東京 notes",
    "首都 の メモ",
    ["東京 は 日本 の 首都 です", "東京 2020 was held in 2021, a run of bad luck"],
)
BLANK: Page = ("Blank page", "A page whose body holds only headings has no statement.", [])
PAGES = [TRAINING, TRAVEL, RUSSIAN, JAPANESE, BLANK]

QUERIES = [
    "run",
    "How long are the running runs in Zürich?",  # stop words; two words with one stem
    "cafe 42 km museum",
    "Москва столица 東京 首都 2021",
    "naive resume of the day",
    "zeppelin",  # in no statement
    "blank page",  # only in the page without statements
]


def blob(page: Page) -> bytes:
    """The terms blob of *page*."""
    return encode_terms(*page)


def fts5_tokens(texts: list[str]) -> list[list[str]]:
    """The tokens a real ``porter unicode61`` FTS5 table indexes for each of *texts*."""
    found: list[list[str]] = [[] for _ in texts]
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(body, tokenize='porter unicode61')")
        conn.execute("CREATE VIRTUAL TABLE v USING fts5vocab(t, instance)")
        conn.executemany("INSERT INTO t(rowid, body) VALUES (?, ?)", enumerate(texts))
        for doc, term in conn.execute("SELECT doc, term FROM v ORDER BY doc, offset"):
            found[doc].append(term)
    return found


def fts5_rows(title: str, body: str) -> list[tuple[str, int, str, int]]:
    """The ``fts5vocab`` rows (term, doc, col, offset) of a real FTS5 table of the one row given."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(title, body, tokenize='porter unicode61')")
        conn.execute("CREATE VIRTUAL TABLE v USING fts5vocab(t, instance)")
        conn.execute("INSERT INTO t(rowid, title, body) VALUES (7, ?, ?)", (title, body))
        return conn.execute("SELECT term, doc, col, offset FROM v ORDER BY col, offset").fetchall()


def fts5_best(pages: list[Page], words: list[str]) -> list[float]:
    """Per page, the best ``-bm25()`` of its statements in a real FTS5 table of them.

    The table holds one row ``(title, statement)`` per statement of *pages* and is
    asked for *words* joined by ``OR``, as the lab's ranker did.
    """
    best = [0.0] * len(pages)
    owner: list[int] = []
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(title, body, tokenize='porter unicode61')")
        for number, (title, _, statements) in enumerate(pages):
            for statement in statements:
                conn.execute(
                    "INSERT INTO t(rowid, title, body) VALUES (?, ?, ?)",
                    (len(owner), title, statement),
                )
                owner.append(number)
        match = " OR ".join(f'"{word}"' for word in words)
        for rowid, score in conn.execute("SELECT rowid, -bm25(t) FROM t WHERE t MATCH ?", (match,)):
            best[owner[rowid]] = max(best[owner[rowid]], score)
    return best


def decode(data: bytes) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Read a terms blob by its documented layout: page ids, lengths, counts, terms, tfs."""
    (p,) = struct.unpack_from("<I", data)
    ids = list(struct.unpack_from(f"<{p}I", data, 4))
    (m,) = struct.unpack_from("<I", data, 4 + 4 * p)
    start = 8 + 4 * p
    lengths = list(struct.unpack_from(f"<{m}I", data, start))
    counts = list(struct.unpack_from(f"<{m}I", data, start + 4 * m))
    terms = list(struct.unpack_from(f"<{sum(counts)}I", data, start + 8 * m))
    tfs = list(struct.unpack_from(f"<{sum(counts)}H", data, start + 8 * m + 4 * sum(counts)))
    assert len(data) == start + 8 * m + 6 * sum(counts)  # nothing after the last tf
    return ids, lengths, counts, terms, tfs


def crc(token: str) -> int:
    """The term id of an FTS5 token."""
    return zlib.crc32(token.encode())


def ask_in_turns(words: list[str], expected: dict[str, int], offset: int, wrong: list[str]) -> None:
    """Ask 60 times for the ids of 40 of *words*, from *offset* on; note each wrong answer."""
    for turn in range(60):
        chosen = words[(offset + 7 * turn) % 250 :][:40]
        if term_ids(chosen) != [expected[word] for word in chosen]:
            wrong.append(f"offset {offset}, turn {turn}")


def pages_holding(conn: sqlite3.Connection, stem: str) -> int:
    """Number of rows of the table ``lexical`` that hold the term *stem*."""
    row = conn.execute("SELECT doc FROM vocab WHERE term = ?", (stem,)).fetchone()
    return row[0] if row else 0


def search(conn: sqlite3.Connection, query: str) -> tuple[tuple[str, str, bool], list[int]]:
    """Plan *query* for the table ``lexical`` and run it: the plan and its rows, best first.

    The statement is the one the lab measured: the rows that match the gate, scored by
    the scoring words.
    """
    words = query_words(query)
    planned = plan(words, [pages_holding(conn, stem) for (stem,) in fts5_tokens(words)])
    rows = conn.execute(
        "SELECT rowid FROM lexical WHERE lexical MATCH ? AND +rowid IN "
        "(SELECT rowid FROM lexical WHERE lexical MATCH ?) ORDER BY bm25(lexical), rowid",
        planned[:2],
    )
    return planned, [rowid for (rowid,) in rows]


# ---- words ----------------------------------------------------------------------------------


def test_tokens_are_the_lowercase_runs_of_letters_and_digits_in_order() -> None:
    text = "The KISS_WEB_PORT is 8787; don't re-run it, RUN it 2x!\n\tthe end"
    words = [
        "the",
        "kiss",
        "web",
        "port",
        "is",
        "8787",
        "don",
        "t",
        "re",
        "run",
        "it",
        "run",
        "it",
        "2x",
        "the",
        "end",
    ]
    assert tokens(text) == words
    # Text with other than ASCII is cut by the same rule: one more word, the rest as before.
    assert tokens(text + " — Zürich") == [*words, "zürich"]
    for code in range(128):  # every ASCII character between two words, cut both ways
        assert tokens(f"Ab{chr(code)}3D é") == [*tokens(f"Ab{chr(code)}3D"), "é"]
    assert tokens("Ab_3D") == ["ab", "3d"] and tokens("Ab73D") == ["ab73d"]
    assert tokens("Café ÉCOLE naïve x²+½ ١٢٣ Straße") == [
        "café",
        "école",
        "naïve",
        "x²",
        "½",
        "١٢٣",
        "straße",
    ]
    assert tokens("Москва—столица, 東京は首都_です") == ["москва", "столица", "東京は首都", "です"]
    # A word is lowercased after the cut: the dot that İ leaves behind stays in its word.
    assert tokens("İstanbul ve IĞDIR") == ["i\u0307stanbul", "ve", "iğdir"]
    # Text is composed (NFC) before the cut: a decomposed accent does not split its word.
    assert tokens("cafe\u0301ine E\u0301COLE I\u0307zmir") == ["caféine", "école", "i\u0307zmir"]
    # A mark that composes with no letter still ends a word.
    assert tokens("x\u0304s q\u0301uiz") == ["x", "s", "q", "uiz"]
    assert tokens("") == [] and tokens(" \n_-…") == []


def test_folded_text_is_the_words_and_fts5_indexes_ascii_as_it_did_the_raw_text() -> None:
    title = "Port_notes v2"
    body = "The KISS_WEB_PORT is 8787; don't re-run it, RUN it 2x!\n\tthe end " + " ".join(
        f"Ab{chr(code)}3D"
        for code in range(128)  # every ASCII character between two words
    )
    assert folded(title) == "port notes v2" and folded(body).split() == tokens(body)
    assert len(folded(body)) == len(body)  # translated character by character, nothing joined
    rows = fts5_rows(title, body)
    assert fts5_rows(folded(title), folded(body)) == rows  # the same terms at the same places
    assert len(rows) == 16 + 194 + 3 and rows[0] == ("the", 7, "body", 0)
    # Other text: its words alone, a space between two.
    assert folded("Zürich — cafe\u0301ine,  🤔 İzmir_x²") == "zürich caféine i\u0307zmir x²"
    assert folded("") == "" and folded(" \n_-…") == ""


def test_fts5_indexes_every_word_of_a_folded_text_as_one_token() -> None:
    # FTS5 cuts at 21 of the letters and digits Python knows, and so does tokens().
    signs = [*map(chr, range(0x19B0, 0x19C1)), "\u19c8", "\u19c9", "\u1cf2", "\u1cf3"]
    assert fts5_tokens([f"a{sign}b" for sign in signs]) == [["a", "b"]] * 21
    assert tokens(" ".join(f"a{sign}b {sign}" for sign in signs)) == ["a", "b"] * 21
    # Every letter and digit inside a word, then alone.  Each word of the first text holds
    # an "a" or a "b", a token for FTS5: as many tokens as words is one token in each word.
    # A word of the second is then no two tokens, and the same count shows it to be one.
    letters = [chr(code) for code in range(sys.maxunicode + 1) if chr(code).isalnum()]
    for text in (" ".join(f"a{letter}b" for letter in letters), " ".join(letters)):
        words = folded(text)
        assert len(fts5_tokens([words])[0]) == len(words.split()) > 100_000


def test_query_words_are_distinct_and_without_stop_words() -> None:
    assert query_words("What is the port of the daemon, and WHO restarts the Daemon's port?") == [
        "port",
        "daemon",
        "restarts",
        "s",
    ]
    assert query_words("to be or not to be") == []
    assert query_words("") == []
    assert len(STOP_WORDS) == 80 and {"the", "further", "whom"} <= STOP_WORDS
    assert "port" not in STOP_WORDS


# ---- term ids -------------------------------------------------------------------------------


def test_words_that_fts5_stems_or_folds_together_share_an_id() -> None:
    run, runs, running, shouting, ran = term_ids(["run", "runs", "running", "RUNNING", "ran"])
    assert run == runs == running == shouting == crc("run")
    assert ran == crc("ran") != run
    assert term_ids(["café", "cafe", "Cafés", "zürich", "zurich"]) == [
        crc("cafe"),
        crc("cafe"),
        crc("cafe"),
        crc("zurich"),
        crc("zurich"),
    ]
    # No stemming outside English, and none of digits.
    assert term_ids(["москва", "москве", "東京", "42", "421"]) == [
        crc("москва"),
        crc("москве"),
        crc("東京"),
        crc("42"),
        crc("421"),
    ]
    assert term_ids([]) == []
    assert all(0 <= number < 2**32 for number in term_ids(["a", "b", "c", "running"]))


def test_term_ids_are_those_of_the_tokens_a_real_fts5_table_indexes() -> None:
    text = " ".join(part for page in PAGES for part in (page[0], page[1], *page[2]))
    text += " İstanbul ΛΟΓΟΣ λόγος Ωμέγα Straße ǅungla ½ x² ١٢٣ agreed agreement agrees relational"
    words = tokens(text)
    indexed = fts5_tokens([text])[0]
    assert len(indexed) == len(words)  # FTS5 cuts this text at the same places
    assert term_ids(words) == [crc(token) for token in indexed]
    # Asked again, in another order and one at a time: the same ids.
    assert term_ids(words[::-1]) == [crc(token) for token in indexed[::-1]]
    assert [term_ids([word])[0] for word in words] == [crc(token) for token in indexed]
    # More new words in one call than the scratch table takes at once; FTS5 splits the last.
    many = [f"batched{number}ing" for number in range(999)] + ["\u1982\u19b1\u1983"]
    assert term_ids(many) == [crc(found[0]) for found in fts5_tokens(many)]
    # Among them words only FTS5 knows to be one term: its stemmer drops a doubled last digit.
    assert term_ids(["batched11ing", "batched12ing"]) == [crc("batched1"), crc("batched12")]


def test_a_word_fts5_splits_takes_its_first_token_and_one_without_a_token_its_own_crc() -> None:
    # U+19B1 (a New Tai Lue vowel sign) is a letter for Python and a separator for FTS5:
    # no word of tokens() holds it, and term_ids() takes any string.
    word = "\u1982\u19b1\u1982"
    assert tokens(word) == ["\u1982", "\u1982"] == fts5_tokens([word])[0]
    assert term_ids([word, "two words", "x_y"]) == [crc("\u1982"), crc("two"), crc("x")]
    assert tokens("\u19b1") == [] == fts5_tokens(["\u19b1"])[0]
    assert term_ids(["\u19b1", "!?", ""]) == [crc("\u19b1"), crc("!?"), 0]


def test_a_word_sqlite_cannot_store_fails_its_call_and_no_later_one() -> None:
    with pytest.raises(UnicodeEncodeError):
        term_ids(["zebras", "\ud800", "giraffes"])
    # The rows that call left in the scratch table are gone before the next words go in.
    assert term_ids(["okapis", "zebras", "giraffes"]) == [crc("okapi"), crc("zebra"), crc("giraff")]


def test_ids_survive_the_emptying_of_a_full_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    words = [f"bounded{number}ing" for number in range(40)]
    expected = [crc(token) for (token,) in fts5_tokens(words)]
    monkeypatch.setattr(lexical, "CACHE_WORDS", 7)
    # Every call learns words while the cache is over its limit, and empties it.
    for start in range(0, 40, 4):
        assert term_ids(words[start : start + 8]) == expected[start : start + 8]
    assert term_ids(words) == expected
    assert term_ids(words + ["run", "running"]) == [*expected, crc("run"), crc("run")]


def test_term_ids_are_the_same_from_many_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    words = [f"threaded{number}s" for number in range(300)] + ["run", "running", "café"]
    expected = dict(zip(words, (crc(token) for (token,) in fts5_tokens(words)), strict=True))
    monkeypatch.setattr(lexical, "CACHE_WORDS", 50)  # the threads keep emptying the cache
    wrong: list[str] = []
    threads = [
        threading.Thread(target=ask_in_turns, args=(words, expected, offset, wrong))
        for offset in range(0, 240, 30)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrong == []


# ---- the terms blob -------------------------------------------------------------------------


def test_the_blob_holds_the_page_terms_and_each_statement_with_the_title() -> None:
    data = encode_terms("Run notes", "We ran. The runs: a run, running!", ["run running runs", ""])
    run, note, we, ran, the, a = term_ids(["run", "notes", "we", "ran", "the", "a"])
    ids, lengths, counts, terms, tfs = decode(data)
    assert ids == sorted({run, note, we, ran, the, a})
    # Title + statement: "run notes run running runs", then the title alone.
    assert lengths == [5, 2] and counts == [2, 2]
    assert terms == sorted([run, note]) * 2
    assert dict(zip(terms[:2], tfs[:2], strict=True)) == {run: 4, note: 1}
    assert tfs[2:] == [1, 1]
    # The page part read back: sorted, distinct, uint32.
    read = page_term_ids(data)
    assert read.dtype == np.dtype("<u4") and read.tolist() == ids


def test_a_blob_without_statements_or_without_words() -> None:
    assert decode(encode_terms("Only a title", "", [])) == (
        sorted(term_ids(["only", "a", "title"])),
        [],
        [],
        [],
        [],
    )
    assert encode_terms("", "", []) == bytes(8)
    assert decode(encode_terms("", " \n", ["", "--"])) == ([], [0, 0], [0, 0], [], [])
    assert page_term_ids(bytes(8)).tolist() == []


def test_a_term_frequency_is_capped_at_65535_and_the_length_is_not() -> None:
    data = encode_terms("", "spam", ["spam " * 70_000 + "eggs"])
    _, lengths, counts, terms, tfs = decode(data)
    assert lengths == [70_001] and counts == [2]
    assert dict(zip(terms, tfs, strict=True)) == {crc("spam"): 65535, crc("egg"): 1}


def test_every_page_of_the_fixture_round_trips_and_its_statements_are_in_order() -> None:
    for title, body, statements in PAGES:
        ids, lengths, counts, terms, tfs = decode(encode_terms(title, body, statements))
        assert ids == sorted(set(term_ids(tokens(title) + tokens(body))))
        assert lengths == [len(tokens(title) + tokens(text)) for text in statements]
        position = 0
        for text, count in zip(statements, counts, strict=True):
            expected: dict[int, int] = {}
            for number in term_ids(tokens(title) + tokens(text)):
                expected[number] = expected.get(number, 0) + 1
            assert terms[position : position + count] == sorted(expected)
            assert (
                dict(
                    zip(
                        terms[position : position + count],
                        tfs[position : position + count],
                        strict=True,
                    )
                )
                == expected
            )
            position += count
        assert position == len(terms)


# ---- statement BM25 -------------------------------------------------------------------------


@pytest.mark.parametrize("query", QUERIES)
@pytest.mark.parametrize("pages", [PAGES, PAGES[:2], PAGES[2:], [TRAVEL, BLANK, TRAINING] * 3])
def test_the_best_statement_score_is_the_one_of_fts5(pages: list[Page], query: str) -> None:
    words = query_words(query)
    scores = best_statement_bm25([blob(page) for page in pages], term_ids(words))
    assert scores.dtype == np.float64 and scores.shape == (len(pages),)
    expected = fts5_best(pages, words)
    np.testing.assert_allclose(scores, expected, rtol=1e-6, atol=0.0)
    # A page without statements or without a query word scores exactly zero.
    assert [score == 0.0 for score in scores] == [score == 0.0 for score in expected]


def test_the_scores_cover_matches_misses_and_both_idf_forms() -> None:
    # Guards the comparison above against a fixture that matches nothing.
    words = query_words("Which cafe or museum is 42 km from here?")
    assert words == ["cafe", "museum", "42", "km", "here"]
    scores = best_statement_bm25([blob(page) for page in PAGES], term_ids(words))
    assert scores[0] > scores[1] > 1.0 and scores[2] == scores[3] == scores[4] == 0.0
    # "run" is in more than half of these statements: FTS5 gives it the idf 1e-6.
    pages = [TRAINING, TRAINING, JAPANESE]
    common = best_statement_bm25([blob(page) for page in pages], term_ids(["run"]))
    assert 0.0 < common.max() < 2e-6
    np.testing.assert_allclose(common, fts5_best(pages, ["run"]), rtol=1e-6, atol=0.0)


def test_a_query_word_listed_twice_counts_twice() -> None:
    blobs = [blob(page) for page in PAGES]
    once = best_statement_bm25(blobs, term_ids(["marathon", "km"]))
    twice = best_statement_bm25(blobs, term_ids(["marathon", "km", "marathon", "km"]))
    np.testing.assert_allclose(twice, 2 * once, rtol=1e-12)
    assert once[0] > 0.0
    # FTS5 counts a repeated phrase the same way.
    np.testing.assert_allclose(twice, fts5_best(PAGES, ["marathon", "km"] * 2), rtol=1e-6)


def test_no_blobs_no_statements_or_no_query_ids_score_zero() -> None:
    assert best_statement_bm25([], term_ids(["run"])).tolist() == []
    assert best_statement_bm25([], []).tolist() == []
    assert best_statement_bm25([blob(TRAINING), blob(BLANK)], []).tolist() == [0.0, 0.0]
    assert best_statement_bm25([blob(BLANK), bytes(8)], term_ids(["blank"])).tolist() == [0.0, 0.0]


def test_the_statistics_are_those_of_the_blobs_passed() -> None:
    ids = term_ids(["marathon"])
    alone = best_statement_bm25([blob(TRAINING)], ids)[0]
    among = best_statement_bm25([blob(page) for page in PAGES], ids)[0]
    assert 0.0 < alone < among  # the word is rarer among more statements


# ---- the plan -------------------------------------------------------------------------------


def test_a_small_index_is_searched_for_every_word_rarest_first() -> None:
    assert plan([], []) == ("", "", False)
    assert plan(["daemon"], [3]) == ('"daemon"', '"daemon"', True)
    every = '"port" OR "daemon" OR "restart"'
    assert plan(["daemon", "port", "restart"], [40, 7, 40]) == (every, every, True)
    # The budgets are inclusive: together these words are exactly on the gate budget.
    assert plan(["b", "a"], [GATE_BUDGET - 5, 5]) == ('"a" OR "b"', '"a" OR "b"', True)


def test_words_in_no_page_are_dropped_unless_all_are() -> None:
    assert plan(["zeppelin", "daemon", "quux"], [0, 5, 0]) == ('"daemon"', '"daemon"', True)
    nothing = '"zeppelin" OR "quux"'
    assert plan(["zeppelin", "quux"], [0, 0]) == (nothing, nothing, True)


def test_the_gate_takes_the_rarest_words_within_its_budget_and_scoring_goes_on() -> None:
    words = ["common", "rare", "frequent", "everywhere", "medium"]
    pages = [30_000, 100, 400_000, 2_000_000, 15_000]
    # 100 + 15,000 fit the gate; + 30,000 + 400,000 fit the scoring budget; 2,000,000 does not.
    assert plan(words, pages) == (
        '"rare" OR "medium" OR "common" OR "frequent"',
        '"rare" OR "medium"',
        True,
    )
    # The rarest fits the gate, the next is over both budgets: nothing more to score.
    assert plan(["everywhere", "rare"], [2_000_000, 100]) == ('"rare"', '"rare"', True)
    assert plan(["a", "b"], [GATE_BUDGET, 1]) == ('"b" OR "a"', '"b"', True)
    assert plan(["a", "b"], [SCORING_BUDGET - 1, 1]) == ('"b" OR "a"', '"b"', True)
    assert plan(["a", "b"], [SCORING_BUDGET, 1]) == ('"b"', '"b"', True)


def test_one_word_over_the_gate_budget_is_scored_without_a_gate() -> None:
    assert plan(["a"], [GATE_BUDGET + 1]) == ('"a"', "", False)
    assert plan(["a"], [GATE_BUDGET]) == ('"a"', '"a"', True)
    assert plan(["a"], [SCORING_BUDGET]) == ('"a"', "", False)
    # The one word left once those that no page holds are dropped.
    assert plan(["zeppelin", "frequent"], [0, 400_000]) == ('"frequent"', "", False)
    # Only the rarer of two fits the scoring budget: no pair to gate by.
    assert plan(["common", "medium"], [700_000, 600_000]) == ('"medium"', "", False)


def test_a_rarest_word_over_the_scoring_budget_leaves_the_query_without_keywords() -> None:
    assert plan(["everywhere"], [SCORING_BUDGET + 1]) == ("", "", False)
    assert plan(["zeppelin", "everywhere"], [0, 2_000_000]) == ("", "", False)
    assert plan(["common", "medium"], [3_000_000, 2_000_000]) == ("", "", False)


def test_when_the_rarest_word_is_over_the_gate_budget_the_two_rarest_gate_together() -> None:
    both = '"medium" AND "common"'  # a gate whose number of pages the counts do not tell
    # The scoring budget holds both words, then all three.
    assert plan(["common", "medium", "everywhere"], [50_000, 30_000, 2_000_000]) == (
        '"medium" OR "common"',
        both,
        False,
    )
    assert plan(["common", "medium", "frequent"], [50_000, 30_000, 400_000]) == (
        '"medium" OR "common" OR "frequent"',
        both,
        False,
    )
    # Words with equal counts keep the query's order.
    assert plan(["x", "y", "z"], [GATE_BUDGET + 1] * 3) == (
        '"x" OR "y" OR "z"',
        '"x" AND "y"',
        False,
    )


def test_words_are_quoted_as_fts5_strings_and_counts_must_match_the_words() -> None:
    assert plan(['say "hi"', "and", "near"], [1, 2, 3]) == (
        '"say ""hi""" OR "and" OR "near"',
        '"say ""hi""" OR "and" OR "near"',
        True,
    )
    assert plan(['a"', "b"], [GATE_BUDGET + 1, GATE_BUDGET + 2]) == (
        '"a""" OR "b"',
        '"a""" AND "b"',
        False,
    )
    with pytest.raises(ValueError):
        plan(["one", "two"], [1])


def test_the_expressions_of_a_plan_select_the_expected_rows_of_a_real_fts5_table() -> None:
    # 20,010 pages: "report" is in all of them, "weekly" in the last 20,005, two words are rare.
    rare = {3: "saffron", 9: "saffron paprika", 12: "saffron saffron", 20_007: "paprika"}
    rows = [
        (number, f"Report {number}", "weekly " * (number >= 5) + rare.get(number, "status"))
        for number in range(20_010)
    ]
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute(
            "CREATE VIRTUAL TABLE lexical USING fts5(title, body, tokenize='porter unicode61')"
        )
        conn.execute("CREATE VIRTUAL TABLE vocab USING fts5vocab(lexical, row)")
        conn.executemany("INSERT INTO lexical(rowid, title, body) VALUES (?, ?, ?)", rows)
        # Both words are rare (the zeppelin is in no page): a page with either, both first.
        expressions, found = search(conn, "Is there saffron or paprika, or a zeppelin?")
        assert expressions == ('"paprika" OR "saffron"', '"paprika" OR "saffron"', True)
        assert found[0] == 9 and sorted(found) == [3, 9, 12, 20_007]
        # "weekly" (20,005 pages) and "reports" (20,010) do not fit the gate budget beside
        # "saffron": it gates alone, and all three words are scored.
        expressions, found = search(conn, "the weekly saffron reports")
        assert expressions == ('"saffron" OR "weekly" OR "reports"', '"saffron"', True)
        assert found[0] == 12 and sorted(found) == [3, 9, 12]
        # Each word alone is over the gate budget: the pages that hold both, 20,005 of them,
        # which the plan cannot know.
        expressions, found = search(conn, "weekly reports")
        assert expressions == ('"weekly" OR "reports"', '"weekly" AND "reports"', False)
        assert sorted(found) == list(range(5, 20_010))

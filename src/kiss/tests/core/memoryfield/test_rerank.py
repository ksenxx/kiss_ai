# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The second stage of a memory search: a reranker reorders the best first-stage hits.

End to end: real pages, a real index over the offline hashed embedding and
:class:`MemoryTools`.  The rerankers are callables defined here, as the
suite's embedders are.  :class:`OpenRouterReranker` asks a local HTTP
server that answers in the shapes recorded from
``https://openrouter.ai/api/v1/rerank`` on 2026-12-28, or with the bytes
a test gives it, so each of its branches is taken over a real socket; one
live test (skipped without ``OPENROUTER_API_KEY``) asks OpenRouter itself.

The session runs with the stage switched off (``KISS_MEMORY_RERANK=0`` in
``conftest.py``): tools made here without a reranker are the first stage
alone, which the reranked results are compared with.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from kiss.core.memoryfield import rerank as rerank_module
from kiss.core.memoryfield import tools as tools_module
from kiss.core.memoryfield.index import SearchHit, VectorIndex, hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.memoryfield.rerank import RERANK_MODEL, OpenRouterReranker, default_reranker
from kiss.core.memoryfield.tools import MemoryTools
from kiss.core.user_config import save_config
from kiss.tests.conftest import requires_openrouter_api_key
from kiss.tests.core.memoryfield.support import make_tools, profiled
from kiss.tests.core.memoryfield.test_tools import RewritesPageOnceFound
from kiss.tests.lock_injection import inject_stop

QUERY = "saffron threads"
SPICES = """\
- saffron threads are expensive
- cumin is cheap and earthy
- keep saffron threads in a dark jar
- paprika comes sweet or smoked
- saffron threads colour rice yellow
- a pinch of saffron threads is enough
- cinnamon is the bark of a tree"""
TWIN = "- saffron is sold by the gram\n- threads"
# name: (title, summary, body).  For QUERY the first stage ranks them in this order.
PAGES = {
    "spices": ("Spices", "What the rack holds", SPICES),
    "paella": ("Paella", "A rice dish", "- paella takes saffron threads and rice\n- stir it once"),
    "twin-a": ("Twin", "", TWIN),
    "twin-b": ("Twin", "", TWIN),
    "garage": ("Garage", "", "- hammers hang in the garage\n- saffron yellow paint"),
}
THREE = ("spices", "paella", "garage")
FAILED = "Memory rerank failed, the search keeps its first-stage order: "
# Stands for a key, and for text of a reply, that no log line or error may quote.
MARK = "NOT-A-CREDENTIAL"


def write_pages(memory: MemoryDir, *names: str) -> None:
    """Write the pages *names* of :data:`PAGES` into *memory*."""
    for name in names:
        title, summary, body = PAGES[name]
        memory.write(name, body, title=title, summary=summary)


def names(hits: list[SearchHit]) -> list[str]:
    return [hit.name for hit in hits]


def titles(documents: list[str]) -> list[str]:
    """The first line of each document a reranker is shown: the title of its page."""
    return [document.partition("\n")[0] for document in documents]


def stage_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The warnings the memory tools have logged."""
    return [r.getMessage() for r in caplog.records if r.name == tools_module.logger.name]


class TitleReranker:
    """A reranker told the relevance of each page by its title, which keeps what it is shown."""

    def __init__(self, relevances: dict[str, float]) -> None:
        self.relevances = relevances
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, documents))
        return [self.relevances[title] for title in titles(documents)]


def reversing(first: list[SearchHit]) -> TitleReranker:
    """A reranker that finds a page the more relevant the lower the first stage has it.

    Evenly spaced relevances outweigh any first-stage scores: of two
    neighbours the lower one gains ``2 * z`` of one step, which is more
    than the scores can set them apart.
    """
    return TitleReranker({hit.title: float(position) for position, hit in enumerate(first)})


def test_the_reranker_reorders_what_the_first_stage_found(tmp_path: Path) -> None:
    plain = make_tools(tmp_path)
    write_pages(plain.memory, *THREE)
    first = plain.search(QUERY, 3)
    assert names(first) == list(THREE)
    reranker = reversing(first)
    tools = MemoryTools(tmp_path, embed=hashed_embedding, rerank=reranker)
    hits = tools.search(QUERY, 3)
    assert names(hits) == ["garage", "paella", "spices"]
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    # Each hit is the first stage's but for its score.
    assert [replace(hit, score=0.0) for hit in hits] == [
        replace(hit, score=0.0) for hit in reversed(first)
    ]
    # The page that one hit of the first stage would have missed is the best of the pool.
    assert names(tools.search(QUERY, 1)) == ["garage"]
    # The tools and the recall block go through the stage.
    found = [line for line in tools.memory_search(QUERY, k=2).splitlines() if line[0] != " "]
    assert [line.split("  ")[1] for line in found] == ["garage", "paella"]
    pulled = [line for line in tools.memory_pull(QUERY, k=3).splitlines() if line[:4] == "### "]
    assert [line.split()[1] for line in pulled] == ["garage.md", "paella.md", "spices.md"]
    recalled = [line for line in tools.recall(QUERY, k=3).splitlines() if line[:3] == "- `"]
    assert [line.split("`")[1] for line in recalled] == ["garage", "paella", "spices"]
    # One call a search, with the query and the three pages.
    assert len(reranker.calls) == 5
    assert {(query, len(documents)) for query, documents in reranker.calls} == {(QUERY, 3)}


def test_reranked_scores_stay_on_the_first_stage_scale(tmp_path: Path) -> None:
    plain = make_tools(tmp_path)
    write_pages(plain.memory, "spices", "paella")
    better, worse = plain.search(QUERY, 2)
    assert better.score > worse.score
    mean, half = (better.score + worse.score) / 2, (better.score - worse.score) / 2
    # Two candidates stand one deviation either side of their mean, by score and by
    # relevance: z(score) + 2 z(relevance) is -1 and +1, a third of a deviation each.
    tools = MemoryTools(tmp_path, embed=hashed_embedding, rerank=reversing([better, worse]))
    hits = tools.search(QUERY, 2)
    assert names(hits) == [worse.name, better.name]
    assert [hit.score for hit in hits] == pytest.approx([mean + half / 3, mean - half / 3])
    # A reranker that tells the pages apart by nothing leaves their order, and
    # each score a third of its distance from the mean.
    write_pages(plain.memory, "garage")
    first = plain.search(QUERY, 3)
    mean = sum(hit.score for hit in first) / 3
    indifferent = TitleReranker(dict.fromkeys(("Spices", "Paella", "Garage"), 0.5))
    hits = MemoryTools(tmp_path, embed=hashed_embedding, rerank=indifferent).search(QUERY, 3)
    assert names(hits) == names(first)
    assert [hit.score for hit in hits] == pytest.approx(
        [mean + (hit.score - mean) / 3 for hit in first]
    )


def test_only_the_pool_is_reranked_and_the_rest_follows_under_its_last_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools_module, "RERANK_POOL", 3)
    plain = make_tools(tmp_path)
    write_pages(plain.memory, *PAGES)
    first = plain.search(QUERY, 5)
    assert names(first) == list(PAGES)
    assert first[2].score == first[3].score  # the twins
    reranker = TitleReranker({"Spices": 0.5, "Paella": 1.0, "Twin": 0.0})
    tools = MemoryTools(tmp_path, embed=hashed_embedding, rerank=reranker)
    hits = tools.search(QUERY, 5)
    ((_, documents),) = reranker.calls
    assert titles(documents) == ["Spices", "Paella", "Twin"]
    # The first two of the pool change places, the rest of the hits keep theirs.
    assert names(hits) == ["paella", "spices", "twin-a", "twin-b", "garage"]
    # score = mean + deviation * (z(score) + 2 z(relevance)) / 3 over the pool, where
    # deviation * z(score) is the score less the mean and z(relevance) is 0 and +-sqrt(3/2).
    scores = [hit.score for hit in first[:3]]
    mean = sum(scores) / 3
    step = 2 * math.sqrt(1.5) * math.sqrt(sum((score - mean) ** 2 for score in scores) / 3)
    spices, paella, twin = scores
    assert [hit.score for hit in hits[:3]] == pytest.approx(
        [mean + (paella - mean + step) / 3, mean + (spices - mean) / 3,
         mean + (twin - mean - step) / 3]
    )
    # The other twin scored above the pool's last, and is lowered to it; the last page
    # was below it, and keeps its score.
    last = hits[2].score
    assert first[3].score > last > first[4].score
    assert [hit.score for hit in hits[3:]] == [last, first[4].score]
    assert names(tools.search(QUERY, 4)) == ["paella", "spices", "twin-a", "twin-b"]


def test_the_reranker_reads_a_page_as_its_title_over_its_nearest_statements(
    tmp_path: Path,
) -> None:
    shown = ("Spices", "Paella", "Garage", "Threads", "Market")
    reranker = TitleReranker(dict.fromkeys(shown, 1.0))
    tools = MemoryTools(
        tmp_path, embed=hashed_embedding, rerank=reranker, domains={"kiss": "a repository"}
    )
    write_pages(tools.memory, *THREE)
    tools.memory.write("headings", "# Saffron\n## Threads\n", title="Threads", summary="No text")
    tools.indexes["kiss"].memory.write("market", "- the market sells saffron", title="Market")
    hits = tools.search(QUERY, 5)
    assert {hit.name: hit.statements for hit in hits} == {
        "spices": (0, 4, 2, 5),  # the four nearest of its seven, best first
        "paella": (0, 1),
        "garage": (1, 0),
        "headings": (),
        "kiss/market": (0,),
    }
    assert all(hit.statement == (hit.statements or (None,))[0] for hit in hits)
    ((query, documents),) = reranker.calls
    assert query == QUERY
    assert sorted(documents) == [
        "Garage\n- hammers hang in the garage\n- saffron yellow paint",
        "Market\n- the market sells saffron",
        "Paella\n- paella takes saffron threads and rice\n- stir it once",
        # The statements in the order of the page.
        "Spices\n- saffron threads are expensive\n- keep saffron threads in a dark jar\n"
        "- saffron threads colour rice yellow\n- a pinch of saffron threads is enough",
        "Threads\nNo text",  # a page without statements: its title and summary
    ]
    # A page rewritten since it was indexed is read as its title and summary: the
    # statements its hit names are positions in the text that was indexed.
    for name, document in (("paella", "Paella\nA rice dish"), ("garage", "Garage")):
        reranker.calls.clear()
        with profiled(RewritesPageOnceFound(tools.memory, name, "- bananas")):
            tools.search(QUERY, 5)
        ((_, documents),) = reranker.calls
        assert document in documents
        assert not any("bananas" in document for document in documents)


class FailingReranker:
    """A reranker that raises *answer* when that is an exception, and returns it otherwise."""

    def __init__(self, answer: object) -> None:
        self.answer = answer
        self.calls = 0

    def __call__(self, query: str, documents: list[str]) -> Any:
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize(
    "answer",
    [
        RuntimeError("the model is down"),
        TimeoutError("no answer in time"),
        [0.1, 0.2],
        [0.1, math.nan, 0.3],
        [0.1, math.inf, 0.3],
        ["low", "high", "low"],
        None,
    ],
    ids=["raises", "times-out", "too-few", "nan", "infinite", "no-numbers", "nothing"],
)
def test_a_reranker_that_fails_leaves_the_first_stage_order(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, answer: object
) -> None:
    plain = make_tools(tmp_path)
    write_pages(plain.memory, *THREE)
    reranker = FailingReranker(answer)
    tools = MemoryTools(tmp_path, embed=hashed_embedding, rerank=reranker)
    with caplog.at_level(logging.WARNING):
        assert tools.search(QUERY, 2) == plain.search(QUERY, 2)
    assert reranker.calls == 1
    (warning,) = stage_warnings(caplog)
    assert warning.startswith("Memory rerank failed, the search keeps its first-stage order: ")


def test_a_search_with_nothing_to_reorder_does_not_ask_the_reranker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reranker = TitleReranker({})
    tools = MemoryTools(
        tmp_path, embed=hashed_embedding, rerank=reranker, domains={"kiss": "a repository"}
    )
    assert tools.search(QUERY, 3) == []
    write_pages(tools.memory, "spices")
    assert names(tools.search(QUERY, 3)) == ["spices"]
    write_pages(tools.memory, "paella")
    assert tools.search(QUERY, 0) == []
    # The kiss memory was indexed by a process that predates statement vectors, which
    # this search may not write: every memory is ranked by page embedding, by scores
    # that name no statement.
    kiss = tools.indexes["kiss"].memory
    write_pages(kiss, "garage")
    VectorIndex(kiss, embed=hashed_embedding, statements=False).sync()
    monkeypatch.setattr(tools_module, "BACKFILL_SECONDS", 0.0)
    hits = tools.search(QUERY, 3)
    assert names(hits) == ["spices", "paella", "kiss/garage"]
    assert all(hit.by_page and hit.statements == () for hit in hits)
    assert reranker.calls == []


def test_the_default_reranker_needs_a_key_and_can_be_switched_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    assert default_reranker() is None  # the session's KISS_MEMORY_RERANK=0
    monkeypatch.setenv("KISS_MEMORY_RERANK", "1")
    reranker = default_reranker()
    assert isinstance(reranker, OpenRouterReranker) and reranker.model == RERANK_MODEL
    # Without the variable the stored switch decides, which is on by default.
    monkeypatch.delenv("KISS_MEMORY_RERANK")
    assert isinstance(default_reranker(), OpenRouterReranker)
    save_config({"memory_rerank": False})
    assert default_reranker() is None
    monkeypatch.setenv("KISS_MEMORY_RERANK", "on")
    assert isinstance(default_reranker(), OpenRouterReranker)
    for key in ("  ", ""):
        monkeypatch.setenv("OPENROUTER_API_KEY", key)
        assert default_reranker() is None


class _RerankHandler(BaseHTTPRequestHandler):
    """Answers ``POST /api/v1/rerank`` as OpenRouter did on 2026-12-28, or with a fault."""

    server: _RerankServer  # pyright: ignore[reportIncompatibleVariableOverride]

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the requests out of the test output."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(
            {"path": self.path, "authorization": self.headers["Authorization"], "body": body}
        )
        fault = self.server.fault
        if isinstance(fault, bytes):
            self.wfile.write(fault)
            return
        if fault == "silent":
            self.server.release.wait(30)
            return
        if fault == "trickle":
            self._send(200, b" " * 100_000, body_at_once=False)
            return
        if fault == "status":
            reply: Any = {"error": {"message": "Rate limit exceeded", "code": 429}}
            self._send(429, json.dumps(reply).encode())
            return
        if fault == "html":
            self._send(200, b"<html>bad gateway</html>")
            return
        results: list[dict[str, Any]] = [
            {
                "index": index,
                "relevance_score": self.server.relevances[title],
                "document": {"text": body["documents"][index]},
            }
            for index, title in enumerate(titles(body["documents"]))
        ]
        results.sort(key=lambda result: -result["relevance_score"])  # the most relevant first
        reply = {
            "model": "rerank-3",
            "results": results[: body["top_n"] - (fault == "short")],
            "usage": {"total_tokens": 43, "cost": 2.15e-06},
            "provider": "VoyageAI by MongoDB",
            "id": "gen-rerank-1798419565-i3jNjOxybThf9J9znURW",
        }
        if fault == "empty":
            del reply["results"]
        self._send(200, json.dumps(reply).encode())

    def _send(self, status: int, payload: bytes, body_at_once: bool = True) -> None:
        """Send *payload*: whole, or a byte at a time for as long as the test lets it."""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if body_at_once:
            self.wfile.write(payload)
            return
        with suppress(OSError):  # the client hangs up
            for byte in payload:
                if self.server.release.wait(0.05):
                    return
                self.wfile.write(bytes([byte]))
                self.wfile.flush()


class _RerankServer(ThreadingHTTPServer):
    """A local rerank endpoint: the test sets the relevance of each title, or a fault.

    A fault that is bytes is the whole reply (:func:`raw_reply`).
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _RerankHandler)
        self.url = f"http://127.0.0.1:{self.server_port}/api/v1/rerank"
        self.relevances: dict[str, float] = {}
        self.fault: str | bytes = ""
        self.requests: list[dict[str, Any]] = []
        self.release = threading.Event()


def raw_reply(body: bytes, head: bytes = b"HTTP/1.1 200 OK") -> bytes:
    """A whole reply: the status line and headers *head*, then *body*."""
    return b"%s\r\nContent-Length: %d\r\n\r\n%s" % (head, len(body), body)


def reply_of(*results: tuple[object, object]) -> bytes:
    """A whole reply with the ``(index, relevance_score)`` of each of *results*, as they are."""
    listed = [{"index": index, "relevance_score": score} for index, score in results]
    return raw_reply(json.dumps({"results": listed}).encode())


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[_RerankServer]:
    """A local endpoint that :class:`OpenRouterReranker` asks instead of OpenRouter's."""
    server = _RerankServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(rerank_module, "RERANK_ENDPOINT", server.url)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    try:
        yield server
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_the_default_stage_asks_openrouter_with_the_callers_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    endpoint: _RerankServer,
) -> None:
    plain = make_tools(tmp_path)
    write_pages(plain.memory, *THREE)
    first = plain.search(QUERY, 3)
    endpoint.relevances = reversing(first).relevances
    # Made while the stage is off: the reranker is looked up at the first search.
    tools = make_tools(tmp_path)
    monkeypatch.setenv("KISS_MEMORY_RERANK", "1")
    assert names(tools.search(QUERY, 2)) == ["garage", "paella"]
    assert isinstance(tools.rerank, OpenRouterReranker)
    (request,) = endpoint.requests
    assert titles(request["body"].pop("documents")) == ["Spices", "Paella", "Garage"]
    assert request == {
        "path": "/api/v1/rerank",
        "authorization": "Bearer test-key",
        "body": {"model": RERANK_MODEL, "query": QUERY, "top_n": 3},
    }
    # And looked up once: these tools keep their reranker.
    monkeypatch.setenv("KISS_MEMORY_RERANK", "0")
    assert names(tools.search(QUERY, 3)) == ["garage", "paella", "spices"]
    # An endpoint that refuses costs the search its second stage, and nothing else.
    endpoint.fault = "status"
    with caplog.at_level(logging.WARNING):
        assert tools.search(QUERY, 3) == first
    assert stage_warnings(caplog) == [FAILED + "HTTPStatusError (HTTP 429)"]


def test_openrouter_reranker_returns_the_relevances_in_the_order_of_the_documents(
    endpoint: _RerankServer,
) -> None:
    endpoint.relevances = {"a": 0.25, "b": 0.75, "c": 0.5}
    assert OpenRouterReranker("some/model")("q", ["a\none", "b\ntwo", "c"]) == [0.25, 0.75, 0.5]
    assert endpoint.requests[0]["body"] == {
        "model": "some/model", "query": "q", "documents": ["a\none", "b\ntwo", "c"], "top_n": 3,
    }


@pytest.mark.parametrize(
    ("fault", "error"),
    [("status", httpx.HTTPStatusError), ("short", ValueError), ("html", ValueError),
     ("empty", KeyError)],
)
def test_openrouter_reranker_raises_on_a_reply_it_cannot_use(
    endpoint: _RerankServer, fault: str, error: type[Exception]
) -> None:
    endpoint.relevances = {"a": 0.25, "b": 0.75}
    endpoint.fault = fault
    with pytest.raises(error) as raised:
        OpenRouterReranker()("q", ["a", "b"])
    if isinstance(raised.value, httpx.HTTPStatusError):
        assert raised.value.response.status_code == 429


@pytest.mark.parametrize(
    ("fault", "named"),
    [
        pytest.param(reply_of((0, 0.95), (1, 0.93), (0, 0.01)), "ValueError", id="index-twice"),
        pytest.param(reply_of((0, 0.1), (2, 0.9)), "ValueError", id="index-out-of-range"),
        pytest.param(reply_of((False, 0.1), (True, 0.9)), "ValueError", id="index-bool"),
        pytest.param(reply_of((0.0, 0.1), (1.0, 0.9)), "ValueError", id="index-float"),
        pytest.param(reply_of((0, False), (1, True)), "ValueError", id="relevance-bool"),
        pytest.param(reply_of((0, "0.1"), (1, "0.9")), "ValueError", id="relevance-text"),
        pytest.param(reply_of((0, 0.1), (1, math.nan)), "ValueError", id="relevance-nan"),
        pytest.param(reply_of((0, 0.1), (1, -math.inf)), "ValueError", id="relevance-infinite"),
        pytest.param(reply_of((0, 0.1), (1, 10**400)), "ValueError", id="relevance-too-large"),
        pytest.param(reply_of((0, 0.1), (1, MARK)), "ValueError", id="relevance-marked"),
        pytest.param(raw_reply(b"\xff" + MARK.encode()), "ValueError", id="body-not-utf-8"),
        pytest.param(
            raw_reply(MARK.encode() + b"\r\n", b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked"),
            "RemoteProtocolError",
            id="body-not-chunked",
        ),
        pytest.param(
            raw_reply(b"", b"HTTP/1.1 500 " + MARK.encode()),
            "HTTPStatusError (HTTP 500)",
            id="reason-phrase",
        ),
        pytest.param(f"{MARK}-\u0101", "ValueError", id="key-not-ascii"),
        pytest.param(f"{MARK}\nx", "LocalProtocolError", id="key-with-newline"),
    ],
)
def test_openrouter_reranker_refuses_what_is_no_answer_and_quotes_neither_key_nor_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    endpoint: _RerankServer,
    fault: str | bytes,
    named: str,
) -> None:
    """A fault of bytes is the reply about two documents, one of text the key.

    :data:`MARK` stands in a relevance, the body, the reason phrase and the key.
    """
    if isinstance(fault, bytes):
        endpoint.fault = fault
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", fault)
    with pytest.raises(Exception) as raised:
        OpenRouterReranker()("q", ["a", "b"])
    assert type(raised.value).__name__ == named.split()[0]
    assert MARK not in f"{raised.value} {raised.value!r}"
    # The search keeps its first-stage order, and its warning names the error's type alone.
    tools = MemoryTools(tmp_path, embed=hashed_embedding, rerank=OpenRouterReranker())
    write_pages(tools.memory, "spices", "paella")
    with caplog.at_level(logging.WARNING):
        assert names(tools.search(QUERY, 2)) == ["spices", "paella"]
    assert stage_warnings(caplog) == [FAILED + named]
    assert MARK not in caplog.text
    # A key that is no header value is not sent.
    assert len(endpoint.requests) == (2 if isinstance(fault, bytes) else 0)


@pytest.mark.parametrize("fault", ["silent", "trickle"])
def test_openrouter_reranker_gives_up_at_its_deadline(
    endpoint: _RerankServer, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """An endpoint that says nothing, and one that keeps sending bytes of a reply."""
    monkeypatch.setattr(rerank_module, "RERANK_TIMEOUT_SECONDS", 0.5)
    endpoint.fault = fault
    start = time.monotonic()
    with pytest.raises(httpx.HTTPError):
        OpenRouterReranker()("q", ["a", "b"])
    assert 0.4 < time.monotonic() - start < 5.0


class HeldReranker:
    """A reranker that says when it is asked, then waits to be released."""

    def __init__(self) -> None:
        self.asked = threading.Event()
        self.release = threading.Event()
        self.workers: list[threading.Thread] = []

    def __call__(self, query: str, documents: list[str]) -> list[float]:
        self.workers.append(threading.current_thread())
        self.asked.set()
        self.release.wait(60)
        return [float(position) for position in range(len(documents))]


class CountingEmbedding:
    """The offline hashed embedding, which counts the texts it embeds."""

    def __init__(self) -> None:
        self.embedded = 0

    def __call__(self, text: str) -> list[float]:
        self.embedded += 1
        return hashed_embedding(text)


def _search_into(tools: MemoryTools, outcome: list[object]) -> None:
    try:
        outcome.append(tools.search(QUERY, 3))
    except BaseException as e:  # noqa: BLE001 - the stop is the point
        outcome.append(e)


def test_a_search_stopped_during_the_rerank_call_ends_at_once(tmp_path: Path) -> None:
    embedding = CountingEmbedding()
    reranker = HeldReranker()
    tools = MemoryTools(tmp_path, embed=embedding, rerank=reranker)
    write_pages(tools.memory, *THREE)
    outcome: list[object] = []
    task = threading.Thread(target=_search_into, args=(tools, outcome), daemon=True)
    task.start()
    try:
        assert reranker.asked.wait(30), "the search never asked the reranker"
        embedded = embedding.embedded
        assert inject_stop(task) == 1
        task.join(5.0)
        assert not task.is_alive(), "the stop did not land while the reranker was asked"
        assert not reranker.release.is_set()
    finally:
        reranker.release.set()
    assert isinstance(outcome[0], KeyboardInterrupt), outcome
    # The worker left behind ends with its call, and nothing is searched after the stop.
    (worker,) = reranker.workers
    worker.join(5.0)
    assert not worker.is_alive()
    assert embedding.embedded == embedded
    # The tools are as good as before.
    assert names(tools.search(QUERY, 3)) == ["garage", "paella", "spices"]


@pytest.mark.live_api
@requires_openrouter_api_key
def test_live_openrouter_finds_the_relevant_document() -> None:
    documents = [
        "Bread\nKnead the dough for ten minutes, then let it rise.",
        "Paris\nParis is the capital of France.",
        "Berlin\nBerlin is the capital of Germany.",
    ]
    relevances = OpenRouterReranker()("What is the capital of France?", documents)
    assert len(relevances) == 3 and all(0.0 <= relevance <= 1.0 for relevance in relevances)
    assert relevances[1] == max(relevances) and relevances[0] == min(relevances)

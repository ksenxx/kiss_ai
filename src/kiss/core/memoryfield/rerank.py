# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Second stage of a memory search: a cross-encoder reads the query with each of the best hits.

The first stage (:meth:`kiss.core.memoryfield.index.VectorIndex.search`)
scores a page by vectors and words that were computed without the query.
A cross-encoder reads the query and a page together, which is slower and
more exact, so it is asked about the :data:`RERANK_POOL` best hits only,
in one request, and its relevance is fused with the first-stage score
(:func:`fused_order`, :func:`fused_scores`).
:func:`kiss.core.memoryfield.tools.rerank_hits` is the stage itself: it
builds the documents, calls the reranker, and keeps the first-stage
order whenever the reranker fails.

The stage needs an OpenRouter key and can be switched off
(:func:`default_reranker`); without it a search is the first stage alone.
"""

import math
import sys
from collections.abc import Callable
from statistics import fmean, pstdev

from kiss.core import guest, model_access, user_context

RERANK_MODEL = "mongodb/rerank-3"
RERANK_ENDPOINT = "https://openrouter.ai/api/v1/rerank"
# Hits of the first stage, the best ones, that the reranker reads; the
# hits after them keep their order.
RERANK_POOL = 30
# Statements of a hit's page, the nearest to the query, that the reranker
# reads under the page's title.
RERANK_STATEMENTS = 4
# Weight of the reranker's relevance beside the first-stage score, each as
# a z-score over the pool.
RERANK_WEIGHT = 2.0
# Longest a rerank request takes, connection included: a search waits for
# it, and keeps the first-stage order when it does not answer in time.
RERANK_TIMEOUT_SECONDS = 4.0

Reranker = Callable[[str, list[str]], list[float]]
"""``(query, documents) -> the relevance of each document``; higher is more relevant."""


class OpenRouterReranker:
    """Relevance of documents to a query, from a cross-encoder that OpenRouter hosts.

    A call is one request, made with the OpenRouter key of whoever the
    calling thread runs for (:mod:`kiss.core.user_context`) on a
    connection of its own, and holds nothing afterwards: one reranker
    serves any number of threads.  A guest's key is read in the guest's
    store, which is held open meanwhile
    (:func:`kiss.core.guest.store_open`); in a store that is closed no
    key is looked for and no request is made.  The request is not
    charged to a task's budget, like the embedding requests of the
    memory.

    No error of a call quotes the request (its key, query and documents)
    or the reply: one that would is raised anew with a text of this
    module, an error of httpx as its own type.

    Args:
        model: The reranking model, as OpenRouter names it.
    """

    def __init__(self, model: str = RERANK_MODEL) -> None:
        self.model = model

    def __call__(self, query: str, documents: list[str]) -> list[float]:
        """Ask the model how relevant each of *documents* is to *query*, in one request.

        Args:
            query: The search query.
            documents: The texts to judge.

        Returns:
            The relevance of each document, in the order of *documents*.

        Raises:
            FileNotFoundError: The caller is a guest whose store is closed.
            httpx.HTTPError: The request failed, was answered with an
                error status, or was cut at :data:`RERANK_TIMEOUT_SECONDS`.
            ValueError: The request cannot be encoded (a key that is no
                ASCII, a lone surrogate in a text); the reply is no JSON,
                or does not hold one relevance for each document: an index
                is not an ``int`` that is the position of a document, or
                occurs twice, or a relevance is not a finite ``int`` or
                ``float`` (a ``bool`` is neither).
            LookupError: The reply lacks a field.
            TypeError: A field of the reply is of another JSON type.
        """
        import httpx

        from kiss.core.models.stream_abort import RequestAbortWatchdog, make_pool_abortable

        ctx = user_context.current()
        with guest.store_open(None if ctx is None else ctx.store):
            key = model_access.environment_key("OPENROUTER_API_KEY").strip()
        body = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
        }
        with httpx.Client(timeout=RERANK_TIMEOUT_SECONDS) as client:
            # The client's timeout bounds each silence; the watchdog, the
            # whole request, also against a peer that keeps sending bytes.
            make_pool_abortable(client)
            with RequestAbortWatchdog(client, RERANK_TIMEOUT_SECONDS, "memory-rerank-watchdog"):
                try:
                    response = client.post(
                        RERANK_ENDPOINT, json=body, headers={"Authorization": f"Bearer {key}"}
                    )
                except UnicodeEncodeError:
                    # Quotes the header or the body that it cannot encode.
                    raise ValueError("the rerank request cannot be encoded") from None
                except httpx.RequestError as error:
                    # Quotes a header that cannot be sent, and the lines of
                    # a reply that cannot be parsed.
                    raise type(error)("the rerank request failed") from None
        if not response.is_success:
            # raise_for_status() quotes the reply's reason phrase and Location.
            raise httpx.HTTPStatusError(
                f"the rerank request was answered with status {response.status_code}",
                request=response.request,
                response=response,
            )
        try:
            results = response.json()["results"]
        except ValueError:
            # The error of a reply that is no UTF-8 holds the reply.
            raise ValueError("the rerank reply is no JSON") from None
        relevances: dict[int, float] = {}
        for result in results:
            index, relevance = result["index"], result["relevance_score"]
            if type(index) is not int or index in relevances or not 0 <= index < len(documents):
                raise ValueError("the index of a rerank result is no document's, or occurs twice")
            # A NaN is not below the largest float either.
            if type(relevance) not in (int, float) or not abs(relevance) <= sys.float_info.max:
                raise ValueError("the relevance of a rerank result is no finite number")
            relevances[index] = float(relevance)
        if len(relevances) != len(documents):
            raise ValueError(f"{len(relevances)} relevances for {len(documents)} documents")
        return [relevances[position] for position in range(len(documents))]


def default_reranker() -> Reranker | None:
    """The reranker of the memory searches of whoever is current, ``None`` for none.

    An :class:`OpenRouterReranker` when an ``OPENROUTER_API_KEY`` is in
    the environment and is the caller's to use
    (:func:`kiss.core.model_access.environment_key`), unless the stage is
    switched off: by the ``memory_rerank`` key of ``config.json`` (on by
    default), or for one process by the ``KISS_MEMORY_RERANK`` environment
    variable, which wins when it is set (``0``, ``false``, ``no`` and
    ``off`` switch the stage off, anything else on).
    """
    from kiss.core.config import _env_flag
    from kiss.core.user_config import load_config

    if not _env_flag("KISS_MEMORY_RERANK", bool(load_config().get("memory_rerank", True))):
        return None
    if not model_access.environment_key("OPENROUTER_API_KEY").strip():
        return None
    return OpenRouterReranker()


def _standard(values: list[float]) -> list[float]:
    """*values* as z-scores over themselves: all zero when they are all equal."""
    mean = fmean(values)
    deviation = pstdev(values) or 1.0
    return [(value - mean) / deviation for value in values]


def _fused(scores: list[float], relevances: list[float]) -> list[float]:
    """``z(score) + RERANK_WEIGHT * z(relevance)`` of each candidate of a pool.

    Raises:
        ValueError: Unless there is one finite relevance for each score.
    """
    if len(relevances) != len(scores) or not all(map(math.isfinite, relevances)):
        raise ValueError(f"not one finite relevance for each of {len(scores)} scores")
    return [
        score + RERANK_WEIGHT * relevance
        for score, relevance in zip(_standard(scores), _standard(relevances), strict=True)
    ]


def fused_order(scores: list[float], relevances: list[float]) -> list[int]:
    """Order the candidates of a pool by their first-stage scores and their relevances together.

    Args:
        scores: The first-stage score of each candidate, best first.
        relevances: The reranker's relevance of each.

    Returns:
        The positions of the candidates, best first: by descending
        ``z(score) + RERANK_WEIGHT * z(relevance)``, the z-scores taken
        over the pool, equal ones in their first-stage order.

    Raises:
        ValueError: Unless there is one finite relevance for each score.
    """
    fused = _fused(scores, relevances)
    return sorted(range(len(fused)), key=fused.__getitem__, reverse=True)


def fused_scores(scores: list[float], relevances: list[float]) -> list[float]:
    """Score the candidates of a pool after the rerank, on the scale of their first-stage scores.

    Args:
        scores: The first-stage score of each candidate.
        relevances: The reranker's relevance of each.

    Returns:
        For each candidate, the mean of *scores* plus their deviation
        times ``(z(score) + RERANK_WEIGHT * z(relevance)) / (1 +
        RERANK_WEIGHT)``: the scores descend in :func:`fused_order`, and
        are spread about the pool's mean no wider than *scores* are.

    Raises:
        ValueError: Unless there is one finite relevance for each score.
    """
    mean, deviation = fmean(scores), pstdev(scores)
    return [
        mean + deviation * value / (1 + RERANK_WEIGHT) for value in _fused(scores, relevances)
    ]

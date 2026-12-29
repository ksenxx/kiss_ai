# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""1-bit codes of page vectors and the in-memory shortlist of a search.

A float32 page vector of 1,536 dimensions is 6 KB: too much to hold in
memory, and to multiply with a query, for millions of pages.  An index
keeps a *code* of each page vector in memory instead, one bit per
dimension (192 bytes), finds a shortlist of pages with it in two stages
(:meth:`CodeTable.shortlist`) and reads the exact vectors of the shortlist
from its file.

The code of a vector holds the signs of its image under a fixed matrix
with orthonormal columns (:func:`project`): a SimHash.  The number of
bits in which two codes differ estimates the angle between their vectors
for any embedding, which the signs of the raw components do not (the
offline hashed embedding is sparse: most of its components are zero).

Nothing here calls a linear-algebra library.  OpenBLAS runs a product of
the size of one projection on all its threads, and each of them then
spins for about 0.1 s: measured on a store of 100,000 pages, a search
that projected its query with such a product took 0.68 s of CPU time,
and takes 0.04 s with the transform of :func:`project`.

Stage 1 keeps the :data:`SCAN_KEEP` codes nearest to the query's code by
Hamming distance.  Stage 2 orders them by the asymmetric score
(:func:`asymmetric`), for which only the page is reduced to signs and the
query keeps its float components: it follows the cosine more closely than
the Hamming distance does.
"""

import functools
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numpy.typing as npt

# Slots per stored chunk: an index stores the codes of the slots
# ``chunk * CHUNK_SLOTS`` to ``(chunk + 1) * CHUNK_SLOTS - 1`` in one row.
CHUNK_SLOTS = 1024

# Slots that stage 1 keeps (the nearest by Hamming distance) and slots that
# stage 2 keeps of those (the best by asymmetric score).
SCAN_KEEP = 4096
SHORTLIST = 384

# Vectors that :func:`encode` projects at a time: 5 MB of buffers for
# 1,536 dimensions, however many vectors it is given.
_ENCODE_ROWS = 256

# Rows per pass of the scan kernel, the slots a thread of the scan gets at
# least, and the number of threads at most.  Measured with 1,536-bit codes:
# passes of 16,384 rows scan a million codes in 7 ms on 16 threads, passes
# of 4,096 rows in 15 ms (the threads queue for the interpreter lock
# between the passes); handing slots to a thread costs 0.1 ms, which the
# scan of 8,192 codes (0.5 ms on one thread) is worth.
_BLOCK = 16_384
_THREAD_SLOTS = 8192
_THREADS = min(16, os.cpu_count() or 1)

# One distance in this many enters the histogram that bounds the cut of
# stage 1 (:func:`_nearest`).
_SAMPLE_STEP = 8


def words(dims: int) -> int:
    """Return the number of uint64 words in the code of a *dims*-dimensional vector."""
    return -(-dims // 64)


@functools.cache
def _turn(dims: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the two fixed arrays of :func:`project` for vectors of *dims* dimensions.

    Returns:
        ``(cosines, flips)``, both float32: the cosine transform of the
        odd factor of the code length, ``[odd, odd]`` (3 by 3 for 1,536
        bits, 1 by 1 for a power of two), and the ``[dims]`` signs, +1 or
        -1, that the components of a vector are multiplied with first.
    """
    bits = 64 * words(dims)
    rest = np.arange(bits // (bits & -bits)) + 0.5
    cosines = np.sqrt(2) * np.cos(np.pi * np.outer(rest, rest) / len(rest))
    # A bit of SHAKE-256, a stream that never changes, flips the sign of
    # each component of a vector or leaves it: without that the first bit
    # of a code would be the sign of the sum of the components.
    stream = hashlib.shake_256(b"kiss.core.memoryfield.codes").digest(-(-dims // 8))
    flips = np.unpackbits(np.frombuffer(stream, dtype=np.uint8))[:dims]
    return cosines.astype(np.float32), 1 - 2 * flips.astype(np.float32)


def project(vectors: np.ndarray) -> np.ndarray:
    """Return the image of each row of *vectors* under the fixed matrix whose signs make a code.

    The columns of that matrix are at right angles and of one length: it
    turns a vector and stretches no direction.  A matrix of independent
    random entries makes a SimHash too, but one that tells less.  Measured
    on a million hashed embeddings, the 384 slots of a shortlist hold 85%
    of the ten nearest vectors with Gaussian entries and 97% with this
    matrix.

    The matrix is the Kronecker product of Sylvester's Hadamard matrix of
    the largest power of two in the number of bits (its entry ``[i, j]``
    is -1 where ``i & j`` has an odd number of bits) and a cosine
    transform of the rest (3 for 1,536 bits): both have rows at right
    angles, and so has their product.  It is never built.  The Hadamard
    factor is applied as a fast transform, ``log2`` of its size passes of
    additions, which takes 0.1 ms for one vector of 1,536 dimensions and
    0.05 ms a vector for many, on one thread.

    Args:
        vectors: ``[n, dims]`` array of any float dtype, one vector per row;
            ``n`` may be 0.

    Returns:
        ``[n, 64 * words(dims)]`` float32, one column per bit of a code.
        Every process computes the same values, so a code written by one
        process means the same to every other.
    """
    count, dims = vectors.shape
    cosines, flips = _turn(dims)
    odd = len(cosines)
    power = 64 * words(dims) // odd
    flipped = np.zeros((count, power * odd), dtype=np.float32)
    np.multiply(vectors, flips, out=flipped[:, :dims])
    # The Hadamard axis first: every pass below then runs over long
    # stretches of memory, whatever the number of vectors.
    turned = np.einsum("nhb,ab->hna", flipped.reshape(count, power, odd), cosines)
    spare = np.empty_like(turned)
    half = 1
    while half < power:
        # The first axis in full: NumPy cannot infer it (-1) for an empty batch.
        shape = (power // (2 * half), 2, half, count, odd)
        pairs, results = turned.reshape(shape), spare.reshape(shape)
        np.add(pairs[:, 0], pairs[:, 1], out=results[:, 0])
        np.subtract(pairs[:, 0], pairs[:, 1], out=results[:, 1])
        turned, spare = spare, turned
        half *= 2
    images: np.ndarray = turned.transpose(1, 0, 2).reshape(count, power * odd)
    return images


def _pack(bits: np.ndarray) -> np.ndarray:
    """Pack booleans along the last axis into ``'<u8'`` words, bit ``j`` into word ``j // 64``."""
    return np.packbits(bits, axis=-1, bitorder="little").view("<u8")


def encode(vectors: np.ndarray) -> np.ndarray:
    """Return the codes of the rows of *vectors*.

    Bit ``j`` of a code, which is bit ``j % 64`` of its word ``j // 64``, is
    set when component ``j`` of the vector's image (:func:`project`) is
    positive.

    Args:
        vectors: ``[n, dims]`` array of any float dtype, one vector per row.

    Returns:
        ``[n, words(dims)]`` array of ``'<u8'``.
    """
    codes = np.empty((len(vectors), words(vectors.shape[1])), dtype="<u8")
    for start in range(0, len(vectors), _ENCODE_ROWS):
        rows = slice(start, start + _ENCODE_ROWS)
        codes[rows] = _pack(project(vectors[rows]) > 0)
    return codes


def asymmetric(codes: np.ndarray, projected: np.ndarray) -> np.ndarray:
    """Return the asymmetric score of each of *codes* for a projected query.

    The score of a code is ``sum(s[j] * projected[j])`` over its bits, with
    ``s[j]`` +1 for a set bit and -1 otherwise: the product of the query
    with the page vector as far as the code tells it.

    Args:
        codes: ``[n, words]`` C-contiguous array of ``'<u8'`` (:func:`encode`).
        projected: ``[64 * words]`` float32, the image of the query
            (:func:`project`).

    Returns:
        ``[n]`` float32 scores.
    """
    # One table lookup per byte of a code, not one product per bit:
    # ``table[j, b]`` is what the value ``b`` of byte ``j`` adds to a score.
    # Measured on 4,096 codes of 1,536 bits: 2.0 ms; the product with the
    # unpacked bits takes 3.6 ms.
    parts = projected.reshape(-1, 8)
    table = np.empty((len(parts), 256), dtype=np.float32)
    # The value 0 has every bit clear; setting bit ``i`` of a value adds
    # twice component ``i``, so each bit doubles the filled part.
    table[:, 0] = -parts.sum(axis=1)
    for bit in range(8):
        filled = 1 << bit
        np.add(table[:, :filled], 2 * parts[:, bit, None], out=table[:, filled : 2 * filled])
    positions = codes.view(np.uint8) + 256 * np.arange(len(table))
    scores: np.ndarray = table.ravel()[positions].sum(axis=1)
    return scores


@functools.cache
def _pool() -> ThreadPoolExecutor:
    """Return the threads that scan large tables, started with the first such scan."""
    return ThreadPoolExecutor(_THREADS, thread_name_prefix="memoryfield-scan")


def _scan(
    codes: np.ndarray,
    revisions: np.ndarray,
    query: np.ndarray,
    distances: np.ndarray,
    start: int,
    stop: int,
) -> None:
    """Write the Hamming distance to *query* of the slots *start* to *stop* - 1 into *distances*.

    A dead slot gets one more than the number of bits of a code.
    """
    width = codes.shape[1]
    differing = np.empty((_BLOCK, width), dtype=np.uint64)
    counts = np.empty((_BLOCK, width), dtype=np.uint8)
    for low in range(start, stop, _BLOCK):
        high = min(low + _BLOCK, stop)
        rows = high - low
        np.bitwise_xor(codes[low:high], query, out=differing[:rows])
        np.bitwise_count(differing[:rows], out=counts[:rows])
        counts[:rows].sum(axis=1, dtype=distances.dtype, out=distances[low:high])
    np.putmask(distances[start:stop], revisions[start:stop] == 0, 64 * width + 1)


def _distances(codes: np.ndarray, revisions: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Return the distance of every slot to *query* (:func:`_scan`).

    The distances are uint16 while that of a dead slot fits it, which is up
    to 65,472 dimensions, and uint32 for wider codes.
    """
    slots = len(revisions)
    narrow = 64 * codes.shape[1] + 1 <= np.iinfo(np.uint16).max
    distances = np.empty(slots, dtype=np.uint16 if narrow else np.uint32)
    threads = min(_THREADS, slots // _THREAD_SLOTS)
    if threads < 2:
        _scan(codes, revisions, query, distances, 0, slots)
        return distances
    step = -(-slots // threads)
    scans = [
        _pool().submit(_scan, codes, revisions, query, distances, start, min(start + step, slots))
        for start in range(0, slots, step)
    ]
    for scan in scans:
        scan.result()
    return distances


def _nearest(distances: np.ndarray, bits: int, count: int) -> np.ndarray:
    """Return the slots of the *count* smallest of *distances*, in ascending order.

    Only distances up to *bits* count (dead slots lie above); with fewer
    than *count* of them the result is all of them.  Ties at the cut go to
    the lowest slots.
    """
    # np.bincount keeps the interpreter lock, and a histogram of ten million
    # distances takes half as long as their scan.  The histogram of a sample
    # is enough: the count-th smallest distance of the sample is at least the
    # count-th smallest of all, so every slot wanted lies at or under it.
    sample = np.bincount(distances[::_SAMPLE_STEP], minlength=bits + 1)
    bound = min(int(np.searchsorted(np.cumsum(sample[: bits + 1]), count)), bits)
    candidates = np.flatnonzero(distances <= bound)
    order = np.argsort(distances[candidates], kind="stable")[:count]
    nearest: np.ndarray = np.sort(candidates[order])
    return nearest


def _grown(array: np.ndarray, capacity: int) -> np.ndarray:
    """Return a copy of *array* with *capacity* rows, the new ones zero."""
    grown = np.zeros((capacity, *array.shape[1:]), dtype=array.dtype)
    grown[: len(array)] = array
    return grown


class CodeTable:
    """Codes and page revisions of every slot of one index, held in memory.

    A slot is live when its revision is not 0.  :meth:`put_chunk` is the
    only way to change the table.  It writes a chunk in place and may run
    while other threads call :meth:`shortlist`; neither takes a lock, which
    would make the searches of one index wait for each other.  A shortlist
    that runs during a ``put_chunk`` raises nothing and returns only slots
    inside the table: both arrays live in one tuple attribute, which
    ``put_chunk`` replaces in one assignment and ``shortlist`` reads once,
    so a shortlist never works on arrays of different lengths, and what
    NumPy goes through twice (``flatnonzero`` counts, then fills) is a mask
    or a copy of the shortlist's own, never the arrays being written.  It
    is not the shortlist of one state of the table, though.  It can see a
    chunk half replaced (new codes with the old revisions, or only some of
    its slots), and its result can mix slots of the table before the
    ``put_chunk`` and after it, slots that were never live together.  That
    is why its caller checks every slot it gets against the page row of
    that slot.  Two calls of ``put_chunk`` must not overlap.

    Attributes:
        dims: Dimension of the vectors whose codes the table holds.
    """

    def __init__(self, dims: int) -> None:
        """Create a table without slots.

        Args:
            dims: Dimension of the vectors whose codes the table holds.
        """
        self.dims = dims
        # The codes, the revisions and the number of slots in use: the
        # arrays double when they grow, the slots past the highest chunk
        # put are not worth a scan.
        self._state: tuple[np.ndarray, np.ndarray, int] = (
            np.zeros((0, words(dims)), dtype="<u8"),
            np.zeros(0, dtype="<i8"),
            0,
        )

    @property
    def codes(self) -> np.ndarray:
        """``[capacity, words(dims)]`` array of ``'<u8'``: the code of every slot.

        The capacity is a multiple of :data:`CHUNK_SLOTS`; a slot never
        put holds zeros.
        """
        return self._state[0]

    @property
    def revisions(self) -> np.ndarray:
        """``[capacity]`` int64 array: the page revision of every slot, 0 without a live code."""
        return self._state[1]

    def put_chunk(self, chunk: int, codes: bytes, revisions: bytes) -> None:
        """Replace the slots ``chunk * CHUNK_SLOTS`` to ``(chunk + 1) * CHUNK_SLOTS - 1``.

        Args:
            chunk: Number of the chunk.
            codes: The ``CHUNK_SLOTS`` codes of the chunk, row after row,
                as ``'<u8'`` words: ``CHUNK_SLOTS * words(dims) * 8`` bytes.
            revisions: The page revision of each of its slots as ``'<i8'``,
                0 for a slot without a live code: ``CHUNK_SLOTS * 8`` bytes.

        Raises:
            ValueError: *codes* or *revisions* has another length; the
                table is unchanged.
        """
        chunk_codes = np.frombuffer(codes, dtype="<u8").reshape(CHUNK_SLOTS, words(self.dims))
        chunk_revisions = np.frombuffer(revisions, dtype="<i8").reshape(CHUNK_SLOTS)
        all_codes, all_revisions, used = self._state
        stop = (chunk + 1) * CHUNK_SLOTS
        if stop > len(all_revisions):
            capacity = max(stop, 2 * len(all_revisions))
            all_codes, all_revisions = _grown(all_codes, capacity), _grown(all_revisions, capacity)
        # The codes first: a slot that comes to life never shows with a stale code.
        all_codes[stop - CHUNK_SLOTS : stop] = chunk_codes
        all_revisions[stop - CHUNK_SLOTS : stop] = chunk_revisions
        self._state = all_codes, all_revisions, max(used, stop)

    def shortlist(
        self, vector: npt.ArrayLike, keep: int = SHORTLIST, among: np.ndarray | None = None
    ) -> np.ndarray:
        """Return the slots of the live codes most likely nearest to *vector*, best first.

        With at most *keep* live codes the result is every live slot in
        ascending order: the caller scores those pages exactly and needs
        no ranking.  Otherwise stage 1 keeps the ``max(SCAN_KEEP, 8 * keep)``
        live codes nearest to the code of *vector* by Hamming distance, ties
        at the cut going to the lowest slots, and stage 2 returns the *keep*
        of them with the best asymmetric score, ties in slot order.  A call
        that overlaps a :meth:`put_chunk` on another thread may return slots
        of the table before it and after it (see the class).

        Args:
            vector: The query, a unit vector of ``dims`` components.
            keep: Number of slots wanted.
            among: Boolean array by slot: only the slots it holds ``True``
                for count as live, a slot past its end does not.  ``None``
                for every slot.

        Returns:
            At most *keep* slots as int64; none for ``keep <= 0`` and for a
            table without a live code.
        """
        codes, revisions, used = self._state
        codes, revisions = codes[:used], revisions[:used]
        if keep <= 0:
            return np.empty(0, dtype=np.int64)
        if among is not None:
            # A copy of the shortlist's own, in which the other slots are dead.
            wanted = np.zeros(used, dtype=bool)
            wanted[: len(among)] = among[:used]
            revisions = np.where(wanted, revisions, 0)
        # The count of the first slots spares a large table one pass over all of them.
        if np.count_nonzero(revisions[:_BLOCK]) <= keep and np.count_nonzero(revisions) <= keep:
            # flatnonzero counts and then fills, and raises when the two differ: it gets a
            # mask of its own, not the revisions that a put_chunk on another thread may be
            # writing.  Cut to keep: that put_chunk may just have added live slots.
            return np.flatnonzero(revisions != 0)[:keep]
        projected = project(np.asarray(vector, dtype=np.float32)[None, :])[0]
        distances = _distances(codes, revisions, _pack(projected > 0))
        nearest = _nearest(distances, 64 * codes.shape[1], max(SCAN_KEEP, 8 * keep))
        scores = asymmetric(codes[nearest], projected)
        best: np.ndarray = nearest[np.argsort(-scores, kind="stable")[:keep]]
        return best

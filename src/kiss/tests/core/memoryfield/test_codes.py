# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the 1-bit codes: the encoding, the code table and its shortlist.

Everything runs through the public functions of
:mod:`kiss.core.memoryfield.codes` on real arrays.  The expected values are
computed here bit by bit, without the packed-bit routines of the module.

Not tested here: how many threads scan a large table.  That is the machine's
number of cores (16 at most); the test of the threaded scan plants its codes
so that it holds for any number.
"""

import hashlib
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from kiss.core.memoryfield.codes import (
    CHUNK_SLOTS,
    SCAN_KEEP,
    SHORTLIST,
    CodeTable,
    asymmetric,
    encode,
    project,
    words,
)
from kiss.core.memoryfield.index import VectorIndex
from kiss.core.memoryfield.pages import MemoryDir


def projection(dims: int) -> np.ndarray:
    """The matrix that ``project`` applies: its images of the unit vectors are the columns."""
    matrix: np.ndarray = project(np.eye(dims, dtype=np.float32)).T
    return matrix


def unit(vectors: np.ndarray) -> np.ndarray:
    """*vectors* scaled to unit length along the last axis, as float32."""
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    scaled: np.ndarray = (vectors / lengths).astype(np.float32)
    return scaled


def bits_of(codes: np.ndarray) -> np.ndarray:
    """The bits of ``[n, words]`` codes as ``[n, 64 * words]`` ints, bit ``j`` in column ``j``."""
    columns = np.arange(64 * codes.shape[1])
    shifted = codes[:, columns // 64] >> (columns % 64).astype(np.uint64)
    bits: np.ndarray = (shifted & np.uint64(1)).astype(np.int64)
    return bits


def word_of(bits: np.ndarray) -> int:
    """64 booleans as one code word, bit ``j`` worth ``2 ** j``."""
    return sum(1 << int(j) for j in np.flatnonzero(bits))


def flip(word: int, *bits: int) -> int:
    """*word* with the given bits inverted."""
    for bit in bits:
        word ^= 1 << bit
    return word


def random_chunk(rng: np.random.RandomState, dims: int) -> tuple[np.ndarray, np.ndarray]:
    """Random codes and revisions (1 to 999) of one chunk."""
    stored = rng.bytes(CHUNK_SLOTS * words(dims) * 8)
    codes = np.frombuffer(stored, dtype="<u8").reshape(CHUNK_SLOTS, words(dims)).copy()
    return codes, rng.randint(1, 1000, size=CHUNK_SLOTS).astype("<i8")


def filled(dims: int, codes: np.ndarray, revisions: np.ndarray) -> CodeTable:
    """A table with *codes* and *revisions* from slot 0 on; dead slots fill its last chunk."""
    slots = -(-len(codes) // CHUNK_SLOTS) * CHUNK_SLOTS
    all_codes = np.zeros((slots, words(dims)), dtype="<u8")
    all_codes[: len(codes)] = codes
    all_revisions = np.zeros(slots, dtype="<i8")
    all_revisions[: len(revisions)] = revisions
    table = CodeTable(dims)
    for chunk in range(slots // CHUNK_SLOTS):
        rows = slice(chunk * CHUNK_SLOTS, (chunk + 1) * CHUNK_SLOTS)
        table.put_chunk(chunk, all_codes[rows].tobytes(), all_revisions[rows].tobytes())
    return table


def grow(table: CodeTable, chunks: list[tuple[bytes, bytes]]) -> None:
    """Put *chunks* into *table*, chunk 0 first."""
    for chunk, (codes, revisions) in enumerate(chunks):
        table.put_chunk(chunk, codes, revisions)


def toggle(table: CodeTable, chunk: int, states: list[tuple[bytes, bytes]], rounds: int) -> None:
    """Put each of *states* in turn into *chunk* of *table*, *rounds* times in all."""
    for number in range(rounds):
        table.put_chunk(chunk, *states[number % len(states)])


def test_the_projection_is_the_same_matrix_everywhere() -> None:
    assert [words(dims) for dims in (1, 64, 65, 1024, 1536)] == [1, 1, 2, 16, 24]
    matrix = projection(100)
    assert matrix.shape == (128, 100) and matrix.dtype == np.float32
    # Stored codes depend on its values.  No generator and no library decides them: they
    # are +1 and -1 where the number of bits is a power of two.
    assert matrix[0, :6].tolist() == [-1, 1, -1, 1, 1, 1]
    assert matrix[127, :4].tolist() == [-1, -1, 1, 1]
    assert hashlib.sha256(projection(64).tobytes()).hexdigest() == (
        "8d7e8b42a5c931f03d97d9cf8eebb909af1a8ebc1d538177ffdbcd72678462f6"
    )
    assert projection(1536)[0, :3].tolist() == pytest.approx([-1.3660254, 1.0, -0.36602542])
    # Its columns are at right angles and of one length: it stretches no direction.
    for dims in (1, 64, 100, 300, 1536):
        matrix = projection(dims)
        bits = 64 * words(dims)
        assert matrix.shape == (bits, dims)
        np.testing.assert_allclose(matrix.T @ matrix, bits * np.eye(dims), atol=0.01)
        # The image of any vectors is their product with that matrix, alone or among others.
        vectors = unit(np.random.RandomState(dims).standard_normal((300, dims)))
        images = project(vectors)
        assert images.shape == (300, bits) and images.dtype == np.float32
        np.testing.assert_allclose(images, vectors @ matrix.T, atol=1e-4)
        assert np.array_equal(project(vectors[5:6]), images[5:6])
        assert np.array_equal(project(vectors.astype(np.float64)), images)
        # No vector at all has an empty image of the same width.
        nothing = project(vectors[:0])
        assert nothing.shape == (0, bits) and nothing.dtype == np.float32


def test_encode_sets_a_bit_for_each_positive_component_of_the_projected_vector() -> None:
    rng = np.random.RandomState(1)
    for dims in (64, 100):
        vectors = unit(rng.standard_normal((40, dims)))
        projected = np.stack([projection(dims) @ vector for vector in vectors])
        assert np.abs(projected).min() > 1e-4  # no sign hangs on the rounding of a product
        codes = encode(vectors)
        assert codes.shape == (40, words(dims)) and codes.dtype == np.dtype("<u8")
        assert np.array_equal(bits_of(codes), projected > 0)
        # The same code on every call, for a row alone and for any float type.
        assert np.array_equal(encode(vectors), codes)
        assert np.array_equal(encode(vectors[7:8]), codes[7:8])
        assert np.array_equal(encode(vectors.astype(np.float64)), codes)
        assert encode(vectors[:0]).shape == (0, words(dims))
        halves = vectors.astype(np.float16)
        assert np.array_equal(encode(halves), encode(halves.astype(np.float32)))


def test_the_asymmetric_score_is_the_signed_sum_of_the_projected_query() -> None:
    rng = np.random.RandomState(2)
    for dims in (64, 100, 1536):
        codes = encode(unit(rng.standard_normal((50, dims))))
        query = unit(rng.standard_normal(dims))
        projected = projection(dims) @ query
        scores = asymmetric(codes, projected)
        assert scores.shape == (50,) and scores.dtype == np.float32
        signs = 2 * bits_of(codes) - 1
        np.testing.assert_allclose(scores, signs @ projected.astype(np.float64), atol=1e-3)
        # No code scores higher than the query's own: every sign agrees.
        own = asymmetric(encode(query[None, :]), projected)
        assert own[0] == pytest.approx(np.abs(projected).sum(), rel=1e-5)
        assert own[0] > scores.max()


def test_the_nearest_vectors_by_cosine_come_first() -> None:
    rng = np.random.RandomState(3)
    dims, pages = 256, 6000  # more pages than stage 1 keeps
    vectors = unit(rng.standard_normal((pages, dims)))
    query = unit(rng.standard_normal(dims))
    # Twenty pages near the query (cosine 0.99, then 0.90 down to 0.80) among
    # unrelated ones (under 0.3).
    near = rng.choice(pages, size=20, replace=False)
    cosines = np.append(0.99, np.linspace(0.90, 0.80, 19))[:, None]
    across = unit(vectors[near] - np.outer(vectors[near] @ query, query))
    vectors[near] = cosines * query + np.sqrt(1 - cosines**2) * across
    exact = np.argsort(-(vectors @ query), kind="stable")
    assert exact[:20].tolist() == near.tolist() and vectors[exact[20]] @ query < 0.3
    assert near.min() < 4096 < near.max()  # in both blocks of vectors that encode projects
    table = filled(dims, encode(vectors), np.arange(1, pages + 1))
    slots = table.shortlist(query)
    assert slots.dtype == np.int64 and len(slots) == SHORTLIST == len(set(slots.tolist()))
    assert slots[0] == near[0]
    assert set(slots[:20].tolist()) == set(near.tolist())
    assert table.shortlist(query, keep=5).tolist() == slots[:5].tolist()


def test_a_table_with_at_most_keep_live_codes_returns_them_all_in_slot_order() -> None:
    rng = np.random.RandomState(4)
    dims = 64
    vectors = unit(rng.standard_normal((3 * CHUNK_SLOTS, dims)))
    revisions = np.zeros(3 * CHUNK_SLOTS, dtype=np.int64)
    live = [5, 1023, 1024, 2000, 3071]
    revisions[live] = [7, 1, 9, 2, 3]
    table = filled(dims, encode(vectors), revisions)
    query = vectors[2000]
    assert table.shortlist(query).tolist() == live
    assert table.shortlist(query, keep=5).tolist() == live
    assert table.shortlist(query).dtype == np.int64
    # One live code more than wanted: the two stages pick, the query's own page first.
    picked = table.shortlist(query, keep=4)
    assert picked[0] == 2000 and len(picked) == 4 and set(picked.tolist()) < set(live)
    # No live code, no chunk at all, nothing wanted: no slot.
    for nothing in (
        filled(dims, encode(vectors), np.zeros(3 * CHUNK_SLOTS, dtype=np.int64)).shortlist(query),
        CodeTable(dims).shortlist(query),
        table.shortlist(query, keep=0),
        table.shortlist(query, keep=-3),
    ):
        assert nothing.tolist() == [] and nothing.dtype == np.int64


def test_a_dead_slot_is_never_returned_even_with_the_nearest_code() -> None:
    rng = np.random.RandomState(5)
    dims, pages = 128, 1000
    vectors = unit(rng.standard_normal((pages, dims)))
    query = vectors[400]
    revisions = np.arange(1, pages + 1)
    assert filled(dims, encode(vectors), revisions).shortlist(query, keep=20)[0] == 400
    revisions[400] = 0
    revisions[::3] = 0
    table = filled(dims, encode(vectors), revisions)
    slots = table.shortlist(query, keep=20)
    assert len(slots) == 20 and 400 not in slots.tolist() and revisions[slots].all()
    # Nor when every live slot is returned.
    assert table.shortlist(query, keep=pages).tolist() == np.flatnonzero(revisions).tolist()


def test_only_the_slots_asked_for_are_shortlisted() -> None:
    """With *among* the shortlist is that of a table in which every other slot is dead,
    when the two stages pick and when every live slot is returned; a slot past the end
    of the array is not asked for, and the table stays as it was."""
    rng = np.random.RandomState(8)
    dims, pages = 128, 1000
    vectors = unit(rng.standard_normal((pages, dims)))
    query = vectors[400]
    revisions = np.arange(1, pages + 1)
    table = filled(dims, encode(vectors), revisions)
    among = np.zeros(pages, dtype=bool)
    among[1::2] = True  # the odd slots: not the query's own
    alone = filled(dims, encode(vectors), np.where(among, revisions, 0))
    for keep in (20, pages):
        slots = table.shortlist(query, keep=keep, among=among)
        assert slots.tolist() == alone.shortlist(query, keep=keep).tolist()
        assert len(slots) == min(keep, pages // 2) and among[slots].all()
    # An array shorter than the table, and one longer.
    assert table.shortlist(query, keep=pages, among=among[:300]).tolist() == list(range(1, 300, 2))
    everything = np.ones(5 * CHUNK_SLOTS, dtype=bool)
    assert (
        table.shortlist(query, keep=20, among=everything).tolist()
        == table.shortlist(query, keep=20).tolist()
    )
    assert table.revisions[:pages].tolist() == revisions.tolist()


def test_put_chunk_grows_the_table_by_doubling_and_replaces_a_chunk_in_place() -> None:
    rng = np.random.RandomState(6)
    dims = 100
    query = unit(rng.standard_normal(dims))
    table = CodeTable(dims)
    assert table.dims == dims
    assert table.codes.shape == (0, 2) and table.revisions.shape == (0,)
    capacities = []
    expected_codes = np.zeros((12 * CHUNK_SLOTS, 2), dtype="<u8")
    expected_revisions = np.zeros(12 * CHUNK_SLOTS, dtype="<i8")
    for chunk in (0, 1, 5, 6):
        codes, revisions = random_chunk(rng, dims)
        table.put_chunk(chunk, codes.tobytes(), revisions.tobytes())
        capacities.append(len(table.revisions))
        expected_codes[chunk * CHUNK_SLOTS : (chunk + 1) * CHUNK_SLOTS] = codes
        expected_revisions[chunk * CHUNK_SLOTS : (chunk + 1) * CHUNK_SLOTS] = revisions
    # One chunk, doubled, grown to the chunk put (more than double), doubled.
    assert capacities == [CHUNK_SLOTS, 2 * CHUNK_SLOTS, 6 * CHUNK_SLOTS, 12 * CHUNK_SLOTS]
    assert table.codes.dtype == np.dtype("<u8") and table.revisions.dtype == np.dtype("<i8")
    assert np.array_equal(table.codes, expected_codes)
    assert np.array_equal(table.revisions, expected_revisions)
    everything = 12 * CHUNK_SLOTS
    assert table.shortlist(query, keep=everything).tolist() == (
        np.flatnonzero(expected_revisions).tolist()
    )
    # A chunk put again replaces its slots in the same arrays: half of them die and
    # one gets the query's own code, which a search then finds first.
    arrays = table.codes, table.revisions
    codes, revisions = random_chunk(rng, dims)
    revisions[: CHUNK_SLOTS // 2] = 0
    codes[17] = codes[900] = encode(query[None, :])[0]
    table.put_chunk(1, codes.tobytes(), revisions.tobytes())
    assert table.codes is arrays[0] and table.revisions is arrays[1]
    expected_codes[CHUNK_SLOTS : 2 * CHUNK_SLOTS] = codes
    expected_revisions[CHUNK_SLOTS : 2 * CHUNK_SLOTS] = revisions
    assert np.array_equal(table.codes, expected_codes)
    assert np.array_equal(table.revisions, expected_revisions)
    assert table.shortlist(query, keep=3)[0] == CHUNK_SLOTS + 900  # slot 17 of the chunk is dead
    # Chunks of another length are refused and change nothing.
    for bad_codes, bad_revisions in (
        (codes.tobytes()[:-8], revisions.tobytes()),
        (codes.tobytes()[:-3], revisions.tobytes()),
        (codes.tobytes(), revisions.tobytes()[:8]),
        (codes.tobytes(), revisions.tobytes() + bytes(8)),
    ):
        with pytest.raises(ValueError):
            table.put_chunk(2, bad_codes, bad_revisions)
    assert np.array_equal(table.codes, expected_codes)
    assert np.array_equal(table.revisions, expected_revisions)


def test_ties_go_to_the_lowest_slots_in_both_stages() -> None:
    dims = 64
    query = unit(np.random.RandomState(7).standard_normal(dims))
    projected = projection(dims) @ query
    own = word_of(projected > 0)
    # Inverting a bit of the query's own code lowers the score by twice the size of
    # that component of the projected query: the lightest bits cost the least.
    by_size = np.argsort(np.abs(projected)).tolist()
    lightest, second_lightest, *_, second_heaviest, heaviest = by_size
    near = flip(own, heaviest)  # one bit away
    far = flip(own, heaviest, second_heaviest)  # two bits away, scores below `near`
    far_but_best = flip(own, lightest, second_lightest)  # two bits away, scores above `near`
    assert abs(projected[lightest]) + abs(projected[second_lightest]) < abs(projected[heaviest])
    # Slots 0 to 19 are two bits away, the SCAN_KEEP - 6 slots after them one bit away:
    # stage 1 has room for six of the twenty and takes slots 0 to 5.
    words_of_slots = [far] * 20 + [near] * (SCAN_KEEP - 6)
    revisions = np.ones(len(words_of_slots), dtype=np.int64)
    words_of_slots[10] = far_but_best
    cut = filled(dims, np.array(words_of_slots, dtype="<u8")[:, None], revisions)
    # Slot 10 is cut in stage 1, so its score never counts; the slots one bit away tie
    # in stage 2 and come in slot order.
    assert cut.shortlist(query, keep=3).tolist() == [20, 21, 22]
    # With room for every live code in stage 1 (8 * keep), slot 10 leads.
    assert cut.shortlist(query, keep=600).tolist()[:3] == [10, 20, 21]
    # The same code in one of the six lowest slots survives stage 1.
    words_of_slots[10], words_of_slots[3] = far, far_but_best
    kept = filled(dims, np.array(words_of_slots, dtype="<u8")[:, None], revisions)
    assert kept.shortlist(query, keep=3).tolist() == [3, 20, 21]


def test_a_table_scanned_on_threads_gives_the_slots_of_a_naive_computation() -> None:
    rng = np.random.RandomState(8)
    dims, chunks, keep = 64, 257, 40
    codes = np.frombuffer(rng.bytes(chunks * CHUNK_SLOTS * 8), dtype="<u8").reshape(-1, 1).copy()
    assert len(codes) > 16 * 8192  # slots for as many threads as a scan may use
    revisions = rng.randint(0, 4, size=len(codes))  # a quarter of the slots are dead
    query = unit(rng.standard_normal(dims))
    projected = projection(dims) @ query
    own = word_of(projected > 0)
    # Codes one bit from the query's, live and dead, all over the table and at both
    # its ends: the result depends on every thread's part of the scan.
    planted = np.append(np.arange(0, len(codes), 4099), len(codes) - 1)
    codes[planted, 0] = [flip(own, i % 64) for i in range(len(planted))]
    revisions[planted] = np.arange(len(planted)) % 5 != 0
    live = np.flatnonzero(revisions)
    distances = np.array([(word ^ own).bit_count() for word in codes[live, 0].tolist()])
    nearest = np.sort(live[np.lexsort((live, distances))[:SCAN_KEEP]])
    scores = (2 * bits_of(codes[nearest]) - 1) @ projected.astype(np.float64)
    best = np.lexsort((nearest, -scores))[: keep + 1]
    assert (np.diff(-scores[best]) > 1e-4).all()  # float32 rounding cannot reorder them
    expected = nearest[best[:keep]]
    assert set(expected.tolist()) < set(planted[revisions[planted] != 0].tolist())
    assert filled(dims, codes, revisions).shortlist(query, keep=keep).tolist() == expected.tolist()


def test_shortlist_runs_while_another_thread_grows_the_table() -> None:
    rng = np.random.RandomState(9)
    dims, keep = 64, 8
    query = unit(rng.standard_normal(dims))
    alive = np.ones(CHUNK_SLOTS, dtype="<i8").tobytes()
    chunks = [(rng.bytes(CHUNK_SLOTS * 8), alive) for _ in range(300)]
    table = CodeTable(dims)
    with ThreadPoolExecutor(1) as writer:
        growing = writer.submit(grow, table, chunks)
        seen = [table.shortlist(query, keep=keep)]
        while not growing.done():
            seen.append(table.shortlist(query, keep=keep))
        growing.result()
    # Whatever part of the table a shortlist saw, it returned slots of that part.
    for slots in seen:
        assert len(slots) <= keep and len(set(slots.tolist())) == len(slots)
        assert ((slots >= 0) & (slots < 300 * CHUNK_SLOTS)).all()
    # The grown table is the table built by one thread: nine doublings, the same shortlist.
    assert len(table.revisions) == 512 * CHUNK_SLOTS
    codes = np.frombuffer(b"".join(stored for stored, _ in chunks), dtype="<u8")[:, None]
    at_once = filled(dims, codes, np.ones(len(codes), dtype="<i8"))
    expected = at_once.shortlist(query, keep=keep)
    assert table.shortlist(query, keep=keep).tolist() == expected.tolist()


def test_shortlist_runs_while_another_thread_replaces_a_chunk() -> None:
    rng = np.random.RandomState(10)
    dims, chunks = 64, 64
    query = unit(rng.standard_normal(dims))
    stored = rng.bytes(CHUNK_SLOTS * 8)
    dead = bytes(CHUNK_SLOTS * 8)
    some = np.zeros(CHUNK_SLOTS, dtype="<i8")
    some[:256] = 1
    # Chunk 32 has 256 live slots and none in turn.  In the first table they are the only
    # live slots: a shortlist of 384 lists them, one of 100 lists or scans them, as it
    # finds the chunk.  In the second table they come on top of the 1,024 live slots of
    # chunk 0, which every shortlist scans.
    states = [(stored, some.tobytes()), (stored, dead)]
    alive = np.ones(CHUNK_SLOTS, dtype="<i8").tobytes()
    for first, keep in ((dead, SHORTLIST), (dead, 100), (alive, SHORTLIST)):
        table = CodeTable(dims)
        grow(table, [(stored, first)] + [(stored, dead)] * (chunks - 1))
        with ThreadPoolExecutor(1) as writer:
            toggling = writer.submit(toggle, table, 32, states, 20_000)
            seen = [table.shortlist(query, keep=keep)]
            while not toggling.done():
                seen.append(table.shortlist(query, keep=keep))
            toggling.result()
        # No shortlist raised, whatever it saw of the chunk: each is of slots of the table,
        # and of no more than wanted.
        for slots in seen:
            assert len(slots) <= keep and len(set(slots.tolist())) == len(slots)
            assert ((slots >= 0) & (slots < chunks * CHUNK_SLOTS)).all()


def test_codes_too_wide_for_16_bit_distances_are_shortlisted() -> None:
    rng = np.random.RandomState(11)
    dims = 65_473  # 65,536 bits: the distance that marks a dead slot, 65,537, is past uint16
    vectors = unit(rng.standard_normal((5, dims)))
    table = filled(dims, encode(vectors), np.array([4, 0, 6, 1, 9]))
    for slot in (0, 2, 3, 4):
        assert table.shortlist(vectors[slot], keep=1).tolist() == [slot]
    # Slot 1 is dead, and every bit of the code of slot 2 differs from this query's.
    assert sorted(table.shortlist(-vectors[2], keep=3).tolist()) == [0, 3, 4]


def seeded_embedding(text: str) -> list[float]:
    """A unit vector of 1,536 dimensions that only *text* decides."""
    rng = np.random.RandomState(zlib.crc32(text.encode()))
    vector: list[float] = unit(rng.randn(1536)).tolist()
    return vector


def test_a_sync_and_a_search_run_on_the_calling_thread(tmp_path: Path) -> None:
    """Indexing and searching take no more CPU time than wall time.

    OpenBLAS runs a matrix product of the size of one projection on all its
    threads, and each then spins for about 0.1 s: with such a product in a
    sync or a search, this test measures several times more CPU time than
    wall time on a machine with four cores or more.  Where the library has
    one thread, or puts idle threads to sleep at once (Accelerate), it
    cannot tell.
    """
    memory = MemoryDir(tmp_path / "memory")
    pages = SHORTLIST + 100  # more than a shortlist holds: every search projects its query
    for number in range(pages):
        memory.write(f"page-{number}", f"- Note {number} about lot {number * 7919}.\n")
    index = VectorIndex(memory, embed=seeded_embedding, model_code="m")
    cpu, wall = time.process_time(), time.perf_counter()
    assert index.sync().added == pages
    for number in range(40):
        hits = index.search(f"- Note {number} about lot {number * 7919}.", k=5)
        assert hits[0].name == f"page-{number}"
    cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
    assert cpu < 2 * wall

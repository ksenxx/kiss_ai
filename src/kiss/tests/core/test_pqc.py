# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: ``kiss.core.pqc`` with the real ``cryptography``, nothing replaced.

Every test goes through the public functions.  What they make is also
looked at from outside, as another implementation would see it: the HPKE
test vector of draft-ietf-hpke-pq-05 (appendix A.3: ML-KEM-1024,
HKDF-SHA384, AES-256-GCM) opens through ``unseal``; a sealed object, an
encrypted object and a signature are opened, checked and made with the
library called directly; a sealed stream is taken apart and put together
segment by segment with the library's AES-GCM; a derived key is recomputed
from RFC 5869 with ``hmac``; digests are compared with the examples
FIPS 180-4 publishes.

Not reachable here: ``Unavailable``.  It takes a ``cryptography`` without
the ML-KEM and ML-DSA modules (46 and older) or one whose backend refuses
the two algorithms (the wheels of 47.0.0).  The versions this project pins
have both, so here that branch could only be entered with a test double.
It was run by hand in scratch environments with 46.0.5 and 47.0.0: there
every function that needs ML-KEM-1024 or ML-DSA-87 raises ``Unavailable``
and the others work.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import itertools
import mmap
import os
import string
import tracemalloc
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from cryptography.hazmat.primitives import hpke
from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from kiss.core import pqc

CONTEXT = b"kiss-store|alice"
OTHER_CONTEXT = b"kiss-store|bob"
LARGE = 8 * 2**20
SEGMENT = 64 * 1024
SEALED_SEGMENT = SEGMENT + 16
STREAM_HEAD = 9 + 9 + 1568 + 32 + 16
HPKE = hpke.Suite(hpke.KEM.MLKEM1024, hpke.KDF.HKDF_SHA384, hpke.AEAD.AES_256_GCM)

# draft-ietf-hpke-pq-05, appendix A.3.1: the recipient's seed (skRm), the SHA-384 digest of
# its public key (pkRm), the info, the encapsulated key (enc) and the AES-256-GCM key and
# base nonce that HPKE derives from them.  The info is the 40 characters below as they are
# (the draft prints their hexadecimal, "3466..."), not the 20 bytes they spell.
VECTOR_SEED = (
    "73a9ffe155d39edcc023b11171ad6cf541ff85eff68c33b521ba25cbb1b7079b"
    "f848b63f5b8ca53f809255b51f1bef24b342d706a77cb460981e16b2ce737552"
)
VECTOR_PUBLIC_DIGEST = (
    "45013f9046d272630c647b3fcad107ee9fe63b77e11c8bf0"
    "d36cb2e4a20df59e6854e920806580a3272114fc1be6fa45"
)
VECTOR_INFO = b"4f6465206f6e2061204772656369616e2055726e"
VECTOR_KEY = "85147d20f1ff72eb9a5d3de9a3c920ab0cac7b00300e6b07a7f53b87ef07e1b0"
VECTOR_NONCE = "75437389e6da148fdcaa309d"
VECTOR_ENC = (
    "a9a4421ea715fc52329204452922e20220e14c1488bdc5f5b9e33916ff8c4b46481b8cad2a8b383f06b62990"
    "8c71f7f7816afdb03c0a3e97fb58bcddad60cadd46582c182e4c75c69283f5797efae3b0ba5d0957a8ee4608"
    "28c53b925d836a1616e564e0c2df7342400fe16a2efd0d441764328be60229f172d3244102345367ace697c8"
    "332e931b32adbd47ed63854336a5eeb3128a4b555568dfe926206f93c52285fc036e26a5d55e1e40939f8504"
    "877e0eaf2744549e4c6fcc4bf8e85458dc66294699fb146d0be363b03444ee85cdf57cc373d463097b801512"
    "1f91c00b66fd805d32ff0fb09a5c8c5af225f3c7c4d7fb7c4a39cf75878b16d3107edcd80ad10a450b1035b4"
    "144f3d662486b9e05f46f001ff8bf98688ceb4987bb0cdd75f58e184419c80ef55bc4ec0295fb290119af95d"
    "95ba24c0e2d0c371af7ad7a6e4a34b635dbcb2961571eb64e8087b8a2c16b2a2a4f71e94129bbd11bb4a2678"
    "dcafbd23bb6add7a3473880773f9b92812637b672edd418fb2630fe94d481789657d90afa4ceb7617ce2732e"
    "aba2c6a019b03ab7976e886ef9b50affc46676e536575b46dd39fa95e1f6d242914fde952e07c789a6c41b0c"
    "53fa3423173bbaeba6b578c1ef84d5a49a044c69aa6cdba1a7c1b373f31ca39216c8713469b1f37ac6436f4e"
    "c3e202176f767416b45421eee5c9603b26be09ddcceadc052bbc71f5f32867627523772be84e62878bf6882b"
    "5b3c863e0a79c89a2efb0744ce880ebe3f5c729baec24ca2c6541cc79f6e32a8163386a99c527233cfe88521"
    "467c6c2dd786f4957834b4b24729235853622579ddb427929676b8e338de6e08b512c3b26bab191a3d7ea2f9"
    "7f6b5c56d5d92df4e922fbfbe16c748b30ff1d2816d7d8431b79ae3432a9f8d09e9e2577c1c3cf987cfaa17d"
    "699716892d4cbd8d5cb4fed656d58e1b3f5acdc6cac8afd31dc50bdfc8260c379b6479df9770fe752a9c1a34"
    "c5da2671fec505d2da1dcfd3f2231d20a812908e73709d144717ba761ce5e200b65af01ac5fb13e86ccc72cd"
    "ebbac15e0f45ffba10120b844b5c4619ef546d5b493bdbe4c90947bbd3023126c099cc6c5a916a46cef0ba46"
    "5c4d4734f2d0a4504ecc33f674d3e2560d2df0f201acad2988e454be3247aade5b5d7a2ca3059e75f1b09cb3"
    "653aed9139281aa66b21ad3ff8d8c4f331b253078c70173d907e41140307b495cdd83de81b12ada65c441a50"
    "d834c32ed661a1686f2bbc57736b2b859302b545fb2c4214b5cc9b5b85e56c65ae02a1b15e561670019d4776"
    "39773026e3d233578f6a61e721cbb60c17a0d4035704b6dceb65c3e4e28772fd94df756b6a50931224e6d70f"
    "51993031fa96770b1d9df23b6fe1e0b6707e08a95f40357140287586b18f2cebc36544b90a82f086474fd172"
    "8f7d102e9f448f27fc632ec1805e0afe41061ac0501e91b5711e0431a856490ef6b2ce206d51d40dfcb2c632"
    "0aabf4904b9a58220b70bcc99b6a990a56398560dd0bb78aa84bf45e43e0ee4b3e03c5ab31608ead929df2e9"
    "fff6a4ff9e9f863592c471ab12d944ed3eb4ea10d80efc7ca22294b54bccc059f04170bdbd6d0a74f2366c0d"
    "26b97f0c508b3bbb913ce024b1bd3a5c6ec5f0643d2cab3cf78055334bd67e065564830a42c75590bdb5484f"
    "e758902ab79192255c250567b761bec6c6605fccaf50aec508103ea028065c34a799b208654a4b5260a4ff2b"
    "a8100c39ee128eef57ffbe36e009e530fcf215176184f956d875eca94390fa1b3b264d4ce4d1dc0bc042596e"
    "4da23073a4a6fa4bcd2d95380ceca4b4411a5d3726f3e41e5c8c0792ca5b378414e3044df8fe7074245a610c"
    "59c8a741a110a54807d172504ba9a0c078a88c33f610f7ac28e6ca0399fa8dd0a11c4c3bedf6ac81172dd7f6"
    "ee5dc6aeb9aaba4f48e0ffd604df818f06c09734a546f69661e9d0d544c7e4477dd644aa6ba9a243e5f6c941"
    "405a83216b2cb76e1e58cfc7566bafb11de4025cc40b7c24e0439c6ed791bc794b996e7f0473da9a542ff4aa"
    "68c14f224400588b6e4337db6a78558a89ac54f93d2cc076fd15547f1f7618d738c63217e7453d861a714101"
    "9f75cd7ec5a6c0c8b690290ea3d2b61d142cd4803a3cd36b3b0d0b4ba545a454e23c14c723e7f21bc1e9d2b5"
    "71ecdcd21a463a8a793e3013e211a404d414070a1aa635c35e8c8b87"
)


def flipped(blob: bytes, index: int) -> bytes:
    """Return *blob* with one bit of the byte at *index* inverted."""
    changed = bytearray(blob)
    changed[index] ^= 1
    return bytes(changed)


def altered(blob: bytes, step: int = 1) -> Iterator[bytes]:
    """Yield *blob* with a byte changed and cut short at every *step*-th place, then longer."""
    for index in range(0, len(blob), step):
        yield flipped(blob, index)
        yield blob[:index]
    yield blob + b"\x00"


def hkdf_sha384(secret: bytes, info: bytes) -> bytes:
    """Return the first 32 bytes of HKDF-SHA384 of *secret* without salt, as RFC 5869 has it."""
    extracted = hmac.new(bytes(48), secret, hashlib.sha384).digest()
    return hmac.new(extracted, info + b"\x01", hashlib.sha384).digest()[:32]


def cut(data: bytes, size: int) -> list[bytes]:
    """Return *data* in pieces of *size* bytes, the last maybe shorter; no piece of no data."""
    return [data[at : at + size] for at in range(0, len(data), size)]


def sealed_stream(public: bytes, data: bytes, context: bytes = CONTEXT) -> bytes:
    """Return all of the stream that ``seal_stream`` makes of *data*."""
    return b"".join(pqc.seal_stream(public, [data], context))


def opened(key: pqc.SealKey, stream: bytes, context: bytes = CONTEXT, piece: int = 0) -> bytes:
    """Return what ``unseal_stream`` makes of *stream*, whole or in pieces of *piece* bytes."""
    pieces = cut(stream, piece) if piece else [stream]
    return b"".join(pqc.unseal_stream(key, pieces, context))


def stream_by_hand(public: bytes, segments: list[bytes], context: bytes = CONTEXT) -> bytes:
    """Return a sealed stream of the plaintext *segments*, put together as the module's text says.

    Each segment is encrypted with the library called directly, so it can
    have a size that ``seal_stream`` never gives one.
    """
    content_key = os.urandom(32)
    stream = b"KISS-PQ1T" + pqc.seal(public, content_key, b"KISS-PQ1T" + context)
    for index, segment in enumerate(segments):
        last = b"\x01" if index == len(segments) - 1 else b"\x00"
        stream += AESGCM(content_key).encrypt(index.to_bytes(11, "big") + last, segment, context)
    return stream


@pytest.mark.parametrize("size", [0, 1, 4096, LARGE])
def test_data_of_any_size_comes_back(size: int) -> None:
    """Sealed, encrypted and signed data opens and verifies, 8 MB like nothing at all."""
    data = os.urandom(size)
    seal_key, sign_key, key = pqc.new_seal_key(), pqc.new_sign_key(), os.urandom(32)
    assert pqc.unseal(seal_key, pqc.seal(seal_key.public, data, CONTEXT), CONTEXT) == data
    assert pqc.decrypt(key, pqc.encrypt(key, data, CONTEXT), CONTEXT) == data
    assert pqc.verify(sign_key.public, data, pqc.sign(sign_key, data, CONTEXT), CONTEXT)
    assert pqc.derive_key(data + key, CONTEXT) == hkdf_sha384(data + key, CONTEXT)


def test_keys_signatures_and_objects_have_their_sizes() -> None:
    """Keys and signatures have the sizes of FIPS 203 and 204; objects grow by a fixed amount."""
    seal_key, sign_key = pqc.new_seal_key(), pqc.new_sign_key()
    assert seal_key.seed is not None and sign_key.seed is not None
    assert (len(seal_key.public), len(seal_key.seed)) == (1568, 64)
    assert (len(sign_key.public), len(sign_key.seed)) == (2592, 32)
    assert len(pqc.sign(sign_key, b"message", CONTEXT)) == 4627
    assert len(pqc.seal(seal_key.public, b"message", CONTEXT)) == 7 + 9 + 1568 + 16
    assert len(sealed_stream(seal_key.public, b"message")) == 7 + 1634 + 16
    assert len(pqc.encrypt(os.urandom(32), b"message", CONTEXT)) == 7 + 9 + 12 + 16
    assert len(pqc.derive_key(b"secret", CONTEXT)) == 32


def test_nothing_made_twice_is_the_same() -> None:
    """Two keys, seals, encryptions or signatures of one plaintext differ, and all work."""
    seal_key, sign_key, key = pqc.new_seal_key(), pqc.new_sign_key(), os.urandom(32)
    sealed = [pqc.seal(seal_key.public, b"same", CONTEXT) for _ in range(2)]
    encrypted = [pqc.encrypt(key, b"same", CONTEXT) for _ in range(2)]
    signatures = [pqc.sign(sign_key, b"same", CONTEXT) for _ in range(2)]
    assert sealed[0][9:1577] != sealed[1][9:1577] and sealed[0][1577:] != sealed[1][1577:]
    assert encrypted[0][9:21] != encrypted[1][9:21] and encrypted[0][21:] != encrypted[1][21:]
    assert signatures[0] != signatures[1]
    assert [pqc.unseal(seal_key, blob, CONTEXT) for blob in sealed] == [b"same", b"same"]
    assert [pqc.decrypt(key, blob, CONTEXT) for blob in encrypted] == [b"same", b"same"]
    assert all(pqc.verify(sign_key.public, b"same", made, CONTEXT) for made in signatures)
    assert pqc.new_seal_key() != seal_key and pqc.new_sign_key() != sign_key
    streams = [sealed_stream(seal_key.public, b"same") for _ in range(2)]
    assert streams[0][9:STREAM_HEAD] != streams[1][9:STREAM_HEAD]
    assert streams[0][STREAM_HEAD:] != streams[1][STREAM_HEAD:]
    assert [opened(seal_key, stream) for stream in streams] == [b"same", b"same"]


def test_any_changed_missing_or_added_byte_is_refused() -> None:
    """Every byte of an object and of a signed message counts, and of a signature each third."""
    seal_key, sign_key, key = pqc.new_seal_key(), pqc.new_sign_key(), os.urandom(32)
    sealed = pqc.seal(seal_key.public, b"top", CONTEXT)
    encrypted = pqc.encrypt(key, b"top", CONTEXT)
    signature = pqc.sign(sign_key, b"top", CONTEXT)
    for blob in altered(sealed):
        with pytest.raises(pqc.Tampered):
            pqc.unseal(seal_key, blob, CONTEXT)
    for blob in altered(encrypted):
        with pytest.raises(pqc.Tampered):
            pqc.decrypt(key, blob, CONTEXT)
    for blob in altered(signature, step=3):
        assert not pqc.verify(sign_key.public, b"top", blob, CONTEXT)
    for message in altered(b"top"):
        assert not pqc.verify(sign_key.public, message, signature, CONTEXT)
    assert pqc.unseal(seal_key, sealed, CONTEXT) == pqc.decrypt(key, encrypted, CONTEXT) == b"top"
    assert pqc.verify(sign_key.public, b"top", signature, CONTEXT)


def test_another_key_or_another_context_is_refused() -> None:
    """An object opens and a signature verifies only with its key and under its context."""
    seal_key, sign_key, key = pqc.new_seal_key(), pqc.new_sign_key(), os.urandom(32)
    sealed = pqc.seal(seal_key.public, b"top", CONTEXT)
    encrypted = pqc.encrypt(key, b"top", CONTEXT)
    signature = pqc.sign(sign_key, b"top", CONTEXT)
    for context in (OTHER_CONTEXT, b"", CONTEXT[:-1], CONTEXT + b"\x00"):
        with pytest.raises(pqc.Tampered):
            pqc.unseal(seal_key, sealed, context)
        with pytest.raises(pqc.Tampered):
            pqc.decrypt(key, encrypted, context)
        assert not pqc.verify(sign_key.public, b"top", signature, context)
        assert pqc.derive_key(key, context) != pqc.derive_key(key, CONTEXT)
    with pytest.raises(pqc.Tampered):
        pqc.unseal(pqc.new_seal_key(), sealed, CONTEXT)
    with pytest.raises(pqc.Tampered):
        pqc.decrypt(os.urandom(32), encrypted, CONTEXT)
    assert not pqc.verify(pqc.new_sign_key().public, b"top", signature, CONTEXT)
    assert not pqc.verify(sign_key.public[:-1], b"top", signature, CONTEXT)
    # Where the context ends is signed too: its last byte cannot pass for the message's first.
    assert not pqc.verify(sign_key.public, b"|alicetop", signature, b"kiss-store")
    empty = pqc.sign(sign_key, b"top", b"")
    assert pqc.verify(sign_key.public, b"top", empty, b"")
    assert pqc.unseal(seal_key, pqc.seal(seal_key.public, b"top", b""), b"") == b"top"
    assert pqc.decrypt(key, pqc.encrypt(key, b"top", b""), b"") == b"top"


def test_an_object_of_one_kind_or_suite_is_refused_as_another() -> None:
    """A sealed object, an encrypted one and a signature never pass for each other."""
    seal_key, sign_key, key = pqc.new_seal_key(), pqc.new_sign_key(), os.urandom(32)
    sealed = pqc.seal(seal_key.public, b"top", CONTEXT)
    encrypted = pqc.encrypt(key, b"top", CONTEXT)
    signature = pqc.sign(sign_key, b"top", CONTEXT)
    for blob in (encrypted, signature, b"KISS-PQ1E" + sealed[9:], b"KISS-PQ2S" + sealed[9:], b""):
        with pytest.raises(pqc.Tampered):
            pqc.unseal(seal_key, blob, CONTEXT)
    for blob in (sealed, signature, b"KISS-PQ1S" + encrypted[9:], b"KISS-PQ2E" + encrypted[9:]):
        with pytest.raises(pqc.Tampered):
            pqc.decrypt(key, blob, CONTEXT)
    for blob in (sealed, encrypted, b"KISS-PQ1S" + signature):
        assert not pqc.verify(sign_key.public, b"top", blob, CONTEXT)
    stream = sealed_stream(seal_key.public, b"top")
    with pytest.raises(pqc.Tampered):
        pqc.unseal(seal_key, stream, CONTEXT)
    with pytest.raises(pqc.Tampered):
        pqc.decrypt(key, stream, CONTEXT)
    assert not pqc.verify(sign_key.public, b"top", stream, CONTEXT)
    others = (sealed, encrypted, signature, b"KISS-PQ1S" + stream[9:], b"KISS-PQ2T" + stream[9:])
    for blob in (*others, stream[9:], b"KISS-PQ1T" + sealed):
        with pytest.raises(pqc.Tampered):
            opened(seal_key, blob)
    assert opened(seal_key, stream) == b"top"


def test_unseal_opens_the_hpke_test_vector() -> None:
    """``unseal`` derives the key and the nonce that draft-ietf-hpke-pq-05 gives for A.3.

    A ciphertext made with that key and nonce and put behind the vector's
    encapsulated key opens only if ``unseal`` runs HPKE with ML-KEM-1024,
    HKDF-SHA384 and AES-256-GCM, and with the context as ``info``.
    """
    seed = bytes.fromhex(VECTOR_SEED)
    public = mlkem.MLKEM1024PrivateKey.from_seed_bytes(seed).public_key().public_bytes_raw()
    assert hashlib.sha384(public).hexdigest() == VECTOR_PUBLIC_DIGEST
    aes = AESGCM(bytes.fromhex(VECTOR_KEY))
    ciphertext = aes.encrypt(bytes.fromhex(VECTOR_NONCE), b"Beauty is truth", None)
    sealed = b"KISS-PQ1S" + bytes.fromhex(VECTOR_ENC) + ciphertext
    assert pqc.unseal(pqc.SealKey(public, seed), sealed, VECTOR_INFO) == b"Beauty is truth"
    with pytest.raises(pqc.Tampered):
        pqc.unseal(pqc.SealKey(public, seed), sealed, VECTOR_INFO + b"e")


def test_a_sealed_object_is_hpke_behind_a_header() -> None:
    """The library's HPKE opens what ``seal`` made and makes what ``unseal`` opens."""
    key = pqc.new_seal_key()
    assert key.seed is not None
    private = mlkem.MLKEM1024PrivateKey.from_seed_bytes(key.seed)
    sealed = pqc.seal(key.public, b"top", CONTEXT)
    assert sealed[:9] == b"KISS-PQ1S" == pqc.SUITE.encode() + b"S"
    assert HPKE.decrypt(sealed[9:], private, info=CONTEXT) == b"top"
    made = b"KISS-PQ1S" + HPKE.encrypt(b"top", private.public_key(), info=CONTEXT)
    assert pqc.unseal(key, made, CONTEXT) == b"top"


def test_an_encrypted_object_is_aes_256_gcm_behind_a_header() -> None:
    """The library's AES-GCM opens what ``encrypt`` made and makes what ``decrypt`` opens."""
    key, nonce = os.urandom(32), os.urandom(12)
    encrypted = pqc.encrypt(key, b"top", CONTEXT)
    assert encrypted[:9] == b"KISS-PQ1E" == pqc.SUITE.encode() + b"E"
    assert AESGCM(key).decrypt(encrypted[9:21], encrypted[21:], CONTEXT) == b"top"
    made = b"KISS-PQ1E" + nonce + AESGCM(key).encrypt(nonce, b"top", CONTEXT)
    assert pqc.decrypt(key, made, CONTEXT) == b"top"


def test_a_signature_is_ml_dsa_87_over_the_length_the_context_and_the_message() -> None:
    """Any FIPS 204 implementation can check a signature and make one (the relay has to)."""
    key = pqc.new_sign_key()
    assert key.seed is not None
    private = mldsa.MLDSA87PrivateKey.from_seed_bytes(key.seed)
    signed = len(CONTEXT).to_bytes(8, "big") + CONTEXT + b"message"
    assert signed[:8] == b"\x00\x00\x00\x00\x00\x00\x00\x10"
    private.public_key().verify(pqc.sign(key, b"message", CONTEXT), signed)
    assert pqc.verify(key.public, b"message", private.sign(signed), CONTEXT)
    assert not pqc.verify(key.public, b"message", private.sign(b"message"), CONTEXT)


@pytest.mark.parametrize(
    "size", [0, 1, SEGMENT - 1, SEGMENT, SEGMENT + 1, 5 * SEGMENT, 5 * SEGMENT + 123]
)
def test_a_stream_of_any_size_comes_back_however_it_is_cut(size: int) -> None:
    """Nothing, a byte, a segment, a byte more or many segments: the plaintext comes back.

    How the plaintext is cut for sealing and the stream for opening makes
    no difference, and neither do empty pieces.  The stream has its 1634
    bytes and then a piece for each segment, the plaintext comes out a
    segment at a time, and only a stream of nothing has an empty segment.
    """
    key = pqc.new_seal_key()
    data = os.urandom(size)
    last = size - (size - 1) // SEGMENT * SEGMENT if size else 0
    plain_sizes = [SEGMENT] * ((size - 1) // SEGMENT) + [last]
    for chunk in (size + 1, 1000, 7919, SEGMENT, SEGMENT + 1):
        sealed = list(pqc.seal_stream(key.public, cut(data, chunk), CONTEXT))
        assert [len(piece) for piece in sealed] == [STREAM_HEAD, *(n + 16 for n in plain_sizes)]
        stream = b"".join(sealed)
        for piece in (0, 4099, SEALED_SEGMENT, SEALED_SEGMENT + 1):
            assert opened(key, stream, piece=piece) == data
    assert [len(plain) for plain in pqc.unseal_stream(key, [stream], CONTEXT)] == plain_sizes
    with_gaps = [b"", data[:10], b"", b"", data[10:], b""]
    assert opened(key, b"".join(pqc.seal_stream(key.public, with_gaps, CONTEXT))) == data
    assert b"".join(pqc.unseal_stream(key, [b"", *cut(stream, 5000), b""], CONTEXT)) == data


def test_a_stream_goes_in_and_out_a_byte_at_a_time() -> None:
    """Pieces of one byte, at either end, are as good as any."""
    key = pqc.new_seal_key()
    data = os.urandom(SEGMENT + 1)
    stream = b"".join(pqc.seal_stream(key.public, cut(data, 1), CONTEXT))
    assert len(stream) == STREAM_HEAD + SEGMENT + 16 + 1 + 16
    assert opened(key, stream, piece=1) == data


def test_a_sealed_stream_is_aes_256_gcm_segments_behind_a_sealed_content_key() -> None:
    """The library's AES-GCM opens each segment of a stream and makes one that opens.

    The content key is what ``unseal`` finds after the header under
    ``KISS-PQ1T`` and the context, and a key for this stream alone.  A
    segment's nonce is its number in 11 bytes and a last byte that is 1 on
    the last segment only; its associated data is the context.
    """
    key = pqc.new_seal_key()
    data = os.urandom(2 * SEGMENT + 100)
    stream = sealed_stream(key.public, data)
    assert stream[:9] == b"KISS-PQ1T" == pqc.SUITE.encode() + b"T"
    content_key = pqc.unseal(key, stream[9:STREAM_HEAD], b"KISS-PQ1T" + CONTEXT)
    assert len(content_key) == 32
    nonces = [bytes(10) + b"\x00\x00", bytes(10) + b"\x01\x00", bytes(10) + b"\x02\x01"]
    segments = cut(stream[STREAM_HEAD:], SEALED_SEGMENT)
    plain = [
        AESGCM(content_key).decrypt(nonce, segment, CONTEXT)
        for nonce, segment in zip(nonces, segments, strict=True)
    ]
    assert plain == cut(data, SEGMENT)
    assert opened(key, stream_by_hand(key.public, cut(data, SEGMENT))) == data
    with pytest.raises(pqc.Tampered):
        pqc.unseal(key, stream[9:STREAM_HEAD], CONTEXT)
    other = sealed_stream(key.public, data)
    assert pqc.unseal(key, other[9:STREAM_HEAD], b"KISS-PQ1T" + CONTEXT) != content_key


@pytest.mark.parametrize("piece", [0, 4099])
def test_a_stream_that_was_altered_in_any_way_is_refused(piece: int) -> None:
    """Segments moved, repeated, left out or taken from elsewhere, an end cut off or added to.

    And a changed byte: each of the header, the first and the last of the
    content key and of every segment, and every 1009th of the rest; the
    stream cut at each of those places too.
    """
    key = pqc.new_seal_key()
    data = os.urandom(3 * SEGMENT + 100)
    stream = sealed_stream(key.public, data)
    head, sealed = stream[:STREAM_HEAD], cut(stream[STREAM_HEAD:], SEALED_SEGMENT)
    twin = sealed_stream(key.public, data)
    twin_head, twin_sealed = twin[:STREAM_HEAD], cut(twin[STREAM_HEAD:], SEALED_SEGMENT)
    full = sealed_stream(key.public, data[: 2 * SEGMENT])
    forged = {
        "two segments swapped": head + sealed[1] + sealed[0] + sealed[2] + sealed[3],
        "the first segment left out": head + b"".join(sealed[1:]),
        "a middle segment left out": head + sealed[0] + sealed[2] + sealed[3],
        "the last segment left out": head + b"".join(sealed[:3]),
        "a full last segment left out": full[:-SEALED_SEGMENT],
        "a segment twice": head + sealed[0] + sealed[0] + b"".join(sealed[1:]),
        "the last segment twice": stream + sealed[3],
        "the last segment early": head + sealed[0] + sealed[3],
        "a segment after the last": stream + sealed[0],
        "a byte after the last segment": stream + b"\x00",
        "a byte after a full last segment": full + b"\x00",
        "the last byte cut off": stream[:-1],
        "less than a tag left of the last segment": head + b"".join(sealed[:3]) + sealed[3][:15],
        "nothing after the content key": head,
        "the content key cut short": head[:-1],
        "nothing at all": b"",
        "a segment of another stream": head + twin_sealed[0] + b"".join(sealed[1:]),
        "the content key of another stream": twin_head + b"".join(sealed),
    }
    for what, blob in forged.items():
        with pytest.raises(pqc.Tampered):
            opened(key, blob, piece=piece)
            pytest.fail(f"a stream with {what} opened")
    ends = [STREAM_HEAD + count * SEALED_SEGMENT for count in range(4)] + [len(stream)]
    places = {*range(10), *ends[:-1], *(end - 1 for end in ends)}
    for place in sorted(places.union(range(0, len(stream), 1009))):
        with pytest.raises(pqc.Tampered):
            opened(key, flipped(stream, place), piece=piece)
            pytest.fail(f"a stream with byte {place} changed opened")
        with pytest.raises(pqc.Tampered):
            opened(key, stream[:place], piece=piece)
            pytest.fail(f"a stream cut to {place} bytes opened")
    assert opened(key, stream, piece=piece) == opened(key, twin, piece=piece) == data
    assert opened(key, full, piece=piece) == data[: 2 * SEGMENT]


def test_a_stream_opens_only_with_its_key_and_under_its_context() -> None:
    """Another key or context is refused; the context is in the content key and in each segment."""
    key = pqc.new_seal_key()
    stream = sealed_stream(key.public, b"top")
    for context in (OTHER_CONTEXT, b"", CONTEXT[:-1], CONTEXT + b"\x00"):
        with pytest.raises(pqc.Tampered):
            opened(key, stream, context)
    with pytest.raises(pqc.Tampered):
        opened(pqc.new_seal_key(), stream)
    content_key = os.urandom(32)
    head = b"KISS-PQ1T" + pqc.seal(key.public, content_key, b"KISS-PQ1T" + CONTEXT)
    nonce = bytes(11) + b"\x01"
    assert opened(key, head + AESGCM(content_key).encrypt(nonce, b"top", CONTEXT)) == b"top"
    for associated in (OTHER_CONTEXT, b"", None):
        with pytest.raises(pqc.Tampered):
            opened(key, head + AESGCM(content_key).encrypt(nonce, b"top", associated))
    assert opened(key, sealed_stream(key.public, b"top", b""), b"") == b"top"


def test_what_a_stream_gives_out_before_it_is_refused_was_sealed() -> None:
    """Each segment comes out only once it is found authentic; a changed one never does.

    The segments before a changed one come out, as they were sealed, and
    then the stream is refused.  The last segment that is there when the
    end is missing could be the last one of the stream: it is kept back to
    see, so it does not come out either.
    """
    key = pqc.new_seal_key()
    data = os.urandom(3 * SEGMENT + 100)
    stream = sealed_stream(key.public, data)
    for changed in range(4):
        pieces = cut(flipped(stream, STREAM_HEAD + changed * SEALED_SEGMENT + 5), 4099)
        plain = []
        with pytest.raises(pqc.Tampered):
            for segment in pqc.unseal_stream(key, pieces, CONTEXT):
                plain.append(segment)
        assert plain == cut(data, SEGMENT)[:changed]
    without_end = stream[: STREAM_HEAD + 3 * SEALED_SEGMENT]
    plain = []
    with pytest.raises(pqc.Tampered):
        for segment in pqc.unseal_stream(key, [without_end], CONTEXT):
            plain.append(segment)
    assert plain == cut(data, SEGMENT)[:2]


def test_segments_of_sizes_that_seal_stream_never_makes_are_refused() -> None:
    """Only the last segment may be short, and only a stream of nothing has an empty one."""
    key = pqc.new_seal_key()
    data = os.urandom(SEGMENT)
    assert opened(key, stream_by_hand(key.public, [data])) == data
    assert opened(key, stream_by_hand(key.public, [data, b"x"])) == data + b"x"
    assert opened(key, stream_by_hand(key.public, [b""])) == b""
    wrong: list[list[bytes]] = [
        [data, b""],
        [b"", b""],
        [data[:100], data],
        [data + b"x"],
        [data, data + b"x"],
        [],
    ]
    for segments in wrong:
        with pytest.raises(pqc.Tampered):
            opened(key, stream_by_hand(key.public, segments))


def test_a_gibibyte_goes_through_in_a_few_megabytes() -> None:
    """Sealing 1 GiB and opening it again takes the memory of a few segments, not of the stream.

    The plaintext is one piece of 1 MiB, made before the count starts, 1024
    times over; every segment that comes out is compared with its part of
    that piece and dropped.  ``tracemalloc`` then says how much Python
    held at the most while both ends ran: the buffers of both, a segment
    and its ciphertext.  It stays under 8 MiB, a 128th of the stream.
    """
    key = pqc.new_seal_key()
    megabyte = os.urandom(2**20)
    expected = cut(megabyte, SEGMENT)
    tracemalloc.start()
    try:
        sealed = pqc.seal_stream(key.public, itertools.repeat(megabyte, 1024), CONTEXT)
        count = 0
        for segment in pqc.unseal_stream(key, sealed, CONTEXT):
            assert segment == expected[count % 16]
            count += 1
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert count == 2**30 // SEGMENT
    assert peak < 8 * 2**20


def test_one_large_piece_goes_through_in_the_memory_of_a_few_segments() -> None:
    """Neither end copies a piece it is given: 64 MiB in one piece take under 1 MiB more.

    The plaintext and the sealed stream are each one piece, made before
    the count starts, so the count is what each end holds besides it.
    """
    key = pqc.new_seal_key()
    plaintext = bytes(64 * 2**20)
    stream = sealed_stream(key.public, plaintext)
    nothing = bytes(SEGMENT)
    tracemalloc.start()
    try:
        sealed = sum(len(piece) for piece in pqc.seal_stream(key.public, [plaintext], CONTEXT))
        for segment in pqc.unseal_stream(key, [stream], CONTEXT):
            assert segment == nothing
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert sealed == len(stream)
    assert peak < 2**20


def test_derive_key_is_hkdf_sha384() -> None:
    """One secret and context give one key, the one RFC 5869 defines, usable for AES-256."""
    secret = os.urandom(64)
    key = pqc.derive_key(secret, CONTEXT)
    assert key == pqc.derive_key(secret, CONTEXT) == hkdf_sha384(secret, CONTEXT)
    assert key != pqc.derive_key(os.urandom(64), CONTEXT)
    assert pqc.decrypt(key, pqc.encrypt(key, b"top", CONTEXT), CONTEXT) == b"top"
    with pytest.raises(ValueError, match="empty secret"):
        pqc.derive_key(b"", CONTEXT)


def test_digest_is_sha384_in_hex() -> None:
    """The examples of FIPS 180-4 give their published digests, and so every time."""
    assert pqc.digest(b"abc") == (
        "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded163"
        "1a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
    )
    assert pqc.digest(b"a" * 1_000_000) == (
        "9d0e1809716474cb086e834e310a4a1ced149e9c00f24852"
        "7972cec5704c2a5b07b8b3dc38ecc4ebae97ddd87f3d8985"
    )
    data = os.urandom(LARGE)
    first = pqc.digest(data)
    assert first == pqc.digest(data) and len(first) == 96 and first == first.lower()
    assert first != pqc.digest(flipped(data, LARGE - 1))
    in_pieces = pqc.hasher()
    for piece in cut(data, 4099):
        in_pieces.update(piece)
    assert in_pieces.hexdigest() == first
    assert in_pieces.digest() == hashlib.sha384(data).digest() == bytes.fromhex(first)
    assert pqc.hasher().hexdigest() == pqc.digest(b"")


def test_a_key_stored_as_raw_bytes_works_when_loaded(tmp_path: Path) -> None:
    """The two fields of a key are all there is to it; ``repr`` does not show the seed."""
    seal_key, sign_key = pqc.new_seal_key(), pqc.new_sign_key()
    assert seal_key.seed is not None and sign_key.seed is not None
    stored = {
        "kem.pub": seal_key.public,
        "kem": seal_key.seed,
        "sig.pub": sign_key.public,
        "sig": sign_key.seed,
    }
    for name, content in stored.items():
        (tmp_path / name).write_bytes(content)
    loaded = {name: (tmp_path / name).read_bytes() for name in stored}
    loaded_seal = pqc.SealKey(loaded["kem.pub"], loaded["kem"])
    loaded_sign = pqc.SignKey(loaded["sig.pub"], loaded["sig"])
    assert loaded_seal == seal_key and loaded_sign == sign_key
    sealed = pqc.seal(loaded["kem.pub"], b"top", CONTEXT)
    assert pqc.unseal(loaded_seal, sealed, CONTEXT) == pqc.unseal(seal_key, sealed, CONTEXT)
    signature = pqc.sign(loaded_sign, b"message", CONTEXT)
    assert pqc.verify(sign_key.public, b"message", signature, CONTEXT)
    assert repr(seal_key) == f"SealKey(public={seal_key.public!r})"
    assert repr(sign_key) == f"SignKey(public={sign_key.public!r})"
    with pytest.raises(dataclasses.FrozenInstanceError):
        seal_key.seed = None  # type: ignore[misc]


def test_unsealing_and_signing_need_the_seed_of_the_key() -> None:
    """No seed, a cut seed or the seed of another key is a ``ValueError``, not ``Tampered``."""
    seal_key, sign_key = pqc.new_seal_key(), pqc.new_sign_key()
    assert seal_key.seed is not None and sign_key.seed is not None
    sealed = pqc.seal(seal_key.public, b"top", CONTEXT)
    for seed in (None, seal_key.seed[:-1], pqc.new_seal_key().seed, sign_key.seed):
        with pytest.raises(ValueError) as caught:
            pqc.unseal(pqc.SealKey(seal_key.public, seed), sealed, CONTEXT)
        assert type(caught.value) is ValueError
    for seed in (None, sign_key.seed[:-1], pqc.new_sign_key().seed, seal_key.seed):
        with pytest.raises(ValueError) as caught:
            pqc.sign(pqc.SignKey(sign_key.public, seed), b"message", CONTEXT)
        assert type(caught.value) is ValueError
    stream = sealed_stream(seal_key.public, b"top")
    for seed in (None, seal_key.seed[:-1], pqc.new_seal_key().seed, sign_key.seed):
        with pytest.raises(ValueError) as caught:
            opened(pqc.SealKey(seal_key.public, seed), stream)
        assert type(caught.value) is ValueError
    assert issubclass(pqc.Tampered, ValueError) and issubclass(pqc.Unavailable, RuntimeError)


def test_a_key_of_the_wrong_size_is_refused() -> None:
    """``seal`` wants an ML-KEM-1024 public key, ``encrypt`` and ``decrypt`` 32 bytes.

    ``seal_stream`` says so when its first piece is asked for, before it
    takes any of the plaintext.
    """
    public = pqc.new_seal_key().public
    for wrong in (b"", public[:-1], public + b"\x00", b"\xff" * 1568, pqc.new_sign_key().public):
        with pytest.raises(ValueError):
            pqc.seal(wrong, b"top", CONTEXT)
        plaintext = iter([b"top"])
        stream = pqc.seal_stream(wrong, plaintext, CONTEXT)
        with pytest.raises(ValueError) as refused:
            next(stream)
        assert type(refused.value) is ValueError and next(plaintext) == b"top"
    encrypted = pqc.encrypt(os.urandom(32), b"top", CONTEXT)
    for size in (0, 16, 24, 31, 33, 64):
        with pytest.raises(ValueError, match="32 bytes"):
            pqc.encrypt(os.urandom(size), b"top", CONTEXT)
        with pytest.raises(ValueError, match="32 bytes") as caught:
            pqc.decrypt(os.urandom(size), encrypted, CONTEXT)
        assert type(caught.value) is ValueError


def test_two_gibibytes_are_refused_before_the_library_sees_them() -> None:
    """One object holds ``2**31 - 1`` bytes; the library panics on a longer ciphertext.

    None of the 2 GiB is held in memory.  A plaintext that long is refused
    by its length, so its zero pages are never touched.  The object with a
    valid header in front of 2 GiB is an anonymous memory map, of which
    only the page with the header is written; handed the map, the library
    panics as it does with ``bytes`` of that length.
    """
    seal_key, key = pqc.new_seal_key(), os.urandom(32)
    plaintext = bytes(2**31)
    with pytest.raises(ValueError, match="at most 2147483647 bytes"):
        pqc.seal(seal_key.public, plaintext, CONTEXT)
    with pytest.raises(ValueError, match="at most 2147483647 bytes"):
        pqc.encrypt(key, plaintext, CONTEXT)
    with mmap.mmap(-1, 9 + 1568 + 2**31 + 16) as oversized:
        oversized[:9] = b"KISS-PQ1S"
        with pytest.raises(pqc.Tampered):
            pqc.unseal(seal_key, cast(bytes, oversized), CONTEXT)
        oversized[:9] = b"KISS-PQ1E"
        with pytest.raises(pqc.Tampered):
            pqc.decrypt(key, cast(bytes, oversized), CONTEXT)


def test_a_new_token_is_256_random_bits_of_url_safe_text() -> None:
    """A token is 43 characters a URL takes as they are and decodes to 32 bytes."""
    tokens = {pqc.new_token() for _ in range(1000)}
    assert len(tokens) == 1000
    for token in tokens:
        assert len(token) == 43
        assert set(token) <= set(string.ascii_letters + string.digits + "-_")
        assert len(base64.urlsafe_b64decode(token + "=")) == 32


def test_tokens_equal_compares_any_two_strings() -> None:
    """Equal tokens are equal, others are not, and no string makes the comparison raise."""
    token = pqc.new_token()
    assert pqc.tokens_equal(token, "".join(list(token)))
    assert not pqc.tokens_equal(token, token[:-1])
    assert not pqc.tokens_equal(token, token.swapcase())
    assert not pqc.tokens_equal(token, "")
    assert pqc.tokens_equal("", "")
    assert pqc.tokens_equal("clé \ud800", "clé \ud800")
    assert not pqc.tokens_equal("clé \ud800", "clé \ud801")


def test_the_inventory_names_the_cnsa_2_0_algorithms() -> None:
    """Each purpose has its algorithm, none of them classical, in a mapping of the caller's own."""
    inventory = pqc.inventory()
    assert inventory["key establishment"] == "ML-KEM-1024 (FIPS 203)"
    assert inventory["digital signature"].startswith("ML-DSA-87 (FIPS 204)")
    assert inventory["symmetric encryption"].startswith("AES-256-GCM")
    assert inventory["stream encryption"].startswith("STREAM")
    assert "AES-256-GCM" in inventory["stream encryption"]
    assert inventory["hashing"].startswith("SHA-384")
    assert inventory["key derivation"].startswith("HKDF-SHA384")
    for part in ("HPKE", "ML-KEM-1024", "HKDF-SHA384", "AES-256-GCM"):
        assert part in inventory["public-key encryption"]
    named = " ".join(inventory.values())
    for classical in ("RSA", "25519", "P-256", "P-384", "SHA-256", "SHA256", "-768", "-65"):
        assert classical not in named
    inventory.clear()
    assert pqc.inventory()["key establishment"] == "ML-KEM-1024 (FIPS 203)"

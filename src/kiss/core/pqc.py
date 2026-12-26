# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Post-quantum cryptography for KISS: the one module that names an algorithm.

Every algorithm here belongs to the NSA's Commercial National Security
Algorithm Suite 2.0 (CNSA 2.0), and no other is used:

* key establishment: ML-KEM-1024 (FIPS 203), through HPKE in base mode
  (RFC 9180; ML-KEM-1024 is KEM ``0x0042`` of the HPKE registry) with
  HKDF-SHA384 and AES-256-GCM;
* signatures: ML-DSA-87 (FIPS 204), pure (the message is not pre-hashed);
* symmetric encryption: AES-256-GCM (SP 800-38D);
* hashing and key derivation: SHA-384 and HKDF-SHA384 (RFC 5869).

There is no classical algorithm, no hybrid and no fallback.  Where the
installed ``cryptography`` lacks ML-KEM-1024 or ML-DSA-87, the functions
that need them raise :class:`Unavailable`, and the caller goes without the
feature rather than with weaker protection.  The others (:func:`digest`,
:func:`hasher`, :func:`new_token`, :func:`tokens_equal`, :func:`encrypt`,
:func:`decrypt`, :func:`derive_key`) work on every build.

``SUITE`` names this set of algorithms.  A sealed or an encrypted object
starts with nine bytes, the eight ASCII characters of ``SUITE`` and one
for the kind of object, so that objects of a later suite can lie next to
these and be told apart:

* :func:`seal`: ``KISS-PQ1S``, the 1568-byte ML-KEM-1024 ciphertext (HPKE's
  encapsulated key), the AES-256-GCM ciphertext and its 16-byte tag; the
  context is HPKE's ``info``.
* :func:`encrypt`: ``KISS-PQ1E``, a random 12-byte nonce, the AES-256-GCM
  ciphertext and its 16-byte tag; the context is the associated data.
* :func:`seal_stream`: ``KISS-PQ1T``, then a :func:`seal` object of 1625
  bytes that holds 32 random bytes, the content key of this one stream,
  sealed under the context ``KISS-PQ1T`` followed by the stream's context,
  then the plaintext in segments.  Every segment but the last holds 64 KiB
  of plaintext; the last holds what is left, from one byte to 64 KiB, and
  nothing only if the stream is empty.  A segment is its AES-256-GCM
  ciphertext and 16-byte tag under the content key, with the stream's
  context as associated data and a 12-byte nonce made of the segment's
  number, counted from zero, as 11 bytes big-endian, and one byte that is
  1 for the last segment and 0 for the others.

The segments are the STREAM construction of Hoang, Reyhanitabar, Rogaway
and Vizar ("Online Authenticated-Encryption and its Nonce-Reuse
Misuse-Resistance", 2015, section 7) with the segment size and the nonce
of the age file format.  The number in the nonce fixes the place of each
segment, so one that is moved, repeated or left out no longer opens, and
the last byte fixes where the stream ends, so one that was cut short or
given more does not either.  A content key encrypts one stream and its
nonces count up, so no nonce is used twice under a key.

A signature (:func:`sign`) carries no header.  It is the 4627 bytes of an
ML-DSA-87 signature, made with an empty FIPS 204 context string over
``len(context)`` as 8 bytes big-endian, ``context`` and ``message``, in
that order, so that any FIPS 204 implementation can make or check one (the
relay, written in Go, has to).

A *context* is a label the caller chooses to say what an object is and
whose it is (``b"kiss-store|" + slug``).  An object opens or verifies only
under the context it was made with, so it cannot be passed off as another.

An object that does not open raises :class:`Tampered`, whatever the cause:
another key, another context, a changed, missing or added byte, an object
of another kind.  A wrong argument (a key of the wrong size, a key without
its private seed) raises a plain ``ValueError``.
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import itertools
import secrets
from collections.abc import Buffer, Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from cryptography.exceptions import InvalidSignature, InvalidTag, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

if TYPE_CHECKING:  # pragma: no cover - at run time _post_quantum() imports them
    from _hashlib import HASH

    from cryptography.hazmat.primitives import hpke
    from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem

SUITE = "KISS-PQ1"

_SEALED = SUITE.encode() + b"S"
_ENCRYPTED = SUITE.encode() + b"E"
_STREAM = SUITE.encode() + b"T"
_KEM_CIPHERTEXT_SIZE = 1568
_NONCE_SIZE = 12
_TAG_SIZE = 16
_KEY_SIZE = 32
# A sealed stream: its header and the sealed content key, then segments of so much plaintext.
_STREAM_HEAD_SIZE = len(_STREAM) + len(_SEALED) + _KEM_CIPHERTEXT_SIZE + _KEY_SIZE + _TAG_SIZE
_SEGMENT_SIZE = 64 * 1024
# What one AES-GCM call of ``cryptography`` takes.  It refuses a longer plaintext, but a
# longer ciphertext makes it panic (a ``BaseException``), so the openers check the size first.
_MOST_PLAINTEXT = 2**31 - 1


class Unavailable(RuntimeError):  # noqa: N818 - the name the design gives it
    """The installed ``cryptography`` cannot do ML-KEM-1024 or ML-DSA-87.

    The functions that need either raise this instead of using a classical
    algorithm; the caller does without what it wanted them for.
    """


class Tampered(ValueError):  # noqa: N818 - the name the design gives it
    """A sealed or encrypted object did not open.

    It was made with another key or another context, a byte of it was
    changed, removed or added since, or it is not an object of that kind.
    Which of these is not told: the content cannot be trusted in any of them.
    """


class _PostQuantum(NamedTuple):
    """What ``SUITE`` takes from ``cryptography``: HPKE, and how to make and load keys."""

    suite: hpke.Suite
    new_kem_key: Callable[[], mlkem.MLKEM1024PrivateKey]
    kem_private: Callable[[bytes], mlkem.MLKEM1024PrivateKey]
    kem_public: Callable[[bytes], mlkem.MLKEM1024PublicKey]
    new_dsa_key: Callable[[], mldsa.MLDSA87PrivateKey]
    dsa_private: Callable[[bytes], mldsa.MLDSA87PrivateKey]
    dsa_public: Callable[[bytes], mldsa.MLDSA87PublicKey]


@functools.cache
def _post_quantum() -> _PostQuantum:
    """Return the post-quantum parts of ``cryptography``, or raise ``Unavailable``.

    They are missing when ``cryptography`` is too old to have the modules
    (the import fails) or when the OpenSSL it was built against has neither
    algorithm (making a key raises ``UnsupportedAlgorithm``).  Neither
    changes while the process runs, so a build that has them is asked once.
    Nothing else in this module names them: a function that needs them gets
    them here or does not run.
    """
    try:
        from cryptography.hazmat.primitives import hpke
        from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem

        mlkem.MLKEM1024PrivateKey.generate()
        mldsa.MLDSA87PrivateKey.generate()
    except (ImportError, UnsupportedAlgorithm) as error:  # pragma: no cover
        # Not reachable with the versions of cryptography this project pins.
        raise Unavailable(f"cryptography here cannot do {SUITE}: {error}") from error
    return _PostQuantum(
        hpke.Suite(hpke.KEM.MLKEM1024, hpke.KDF.HKDF_SHA384, hpke.AEAD.AES_256_GCM),
        mlkem.MLKEM1024PrivateKey.generate,
        mlkem.MLKEM1024PrivateKey.from_seed_bytes,
        mlkem.MLKEM1024PublicKey.from_public_bytes,
        mldsa.MLDSA87PrivateKey.generate,
        mldsa.MLDSA87PrivateKey.from_seed_bytes,
        mldsa.MLDSA87PublicKey.from_public_bytes,
    )


def _private_key[Key: (mlkem.MLKEM1024PrivateKey, mldsa.MLDSA87PrivateKey)](
    key: SealKey | SignKey, from_seed: Callable[[bytes], Key]
) -> Key:
    """Return the private key that *from_seed* makes of the seed of *key*.

    Raises:
        ValueError: *key* has no seed, the seed has the wrong size, or it is
            the seed of another public key than ``key.public`` (two halves
            that were stored apart and no longer belong together).
    """
    if key.seed is None:
        raise ValueError("this key has no private seed")
    private = from_seed(key.seed)
    if private.public_key().public_bytes_raw() != key.public:
        raise ValueError("the private seed of this key is not that of its public key")
    return private


def _signed_bytes(message: bytes, context: bytes) -> bytes:
    """Return the bytes ML-DSA-87 signs for *message* under *context*.

    The length in front fixes where the context ends, so no other context
    and message give the same bytes.
    """
    return len(context).to_bytes(8, "big") + context + message


def _aes(key: bytes) -> AESGCM:
    """Return AES-256-GCM under *key*; ``ValueError`` unless *key* is 32 bytes long."""
    if len(key) != _KEY_SIZE:
        raise ValueError(f"an AES-256-GCM key is {_KEY_SIZE} bytes long, not {len(key)}")
    return AESGCM(key)


def _require_fits(plaintext: bytes) -> None:
    """Raise ``ValueError`` if *plaintext* is more than one object can hold."""
    if len(plaintext) > _MOST_PLAINTEXT:
        raise ValueError(f"one object holds at most {_MOST_PLAINTEXT} bytes, not {len(plaintext)}")


def _body(blob: bytes, header: bytes, overhead: int) -> memoryview:
    """Return what follows the *header* of *blob*; ``Tampered`` if it cannot be such an object.

    *overhead* is how many bytes longer than its plaintext the rest is.  A
    shorter rest was cut short, and one that would hold more plaintext than
    ``_MOST_PLAINTEXT`` was not made here.  Nothing of *blob* is copied but
    its header (a slice, which a memory map has too), and the rest is a
    view: a sealed store can be large.
    """
    plaintext_size = len(blob) - len(header) - overhead
    if blob[: len(header)] != header or not 0 <= plaintext_size <= _MOST_PLAINTEXT:
        raise Tampered(f"not a {SUITE} object of this kind, or not a whole one")
    return memoryview(blob)[len(header) :]


def digest(data: bytes) -> str:
    """Return the SHA-384 digest of *data* as 96 lowercase hexadecimal characters."""
    return hashlib.sha384(data).hexdigest()


def hasher() -> HASH:
    """Return a new SHA-384 hasher, for data that comes in pieces.

    Give it the pieces in order with ``update(piece)``.  Its ``digest()`` is
    then the 48-byte SHA-384 digest of all of them together, and its
    ``hexdigest()`` is what :func:`digest` returns for them.
    """
    return hashlib.sha384()


def new_token() -> str:
    """Return a new secret token: 256 random bits as 43 URL-safe characters."""
    return secrets.token_urlsafe(32)


def tokens_equal(a: str, b: str) -> bool:
    """Return whether the tokens *a* and *b* are equal, in constant time.

    The time taken does not show where two tokens differ, so a client that
    guesses a secret token learns nothing from how fast it is refused.  A
    lone surrogate, which a JSON frame may carry, is compared like any other
    character instead of raising ``UnicodeEncodeError``.
    """
    return hmac.compare_digest(
        a.encode("utf-8", "surrogatepass"), b.encode("utf-8", "surrogatepass")
    )


@dataclass(frozen=True)
class SealKey:
    """An ML-KEM-1024 key pair, or its public half alone.

    Both fields are raw bytes that can be stored as they are and passed back
    in.  ``repr`` leaves the seed out so that it does not end up in a log.

    Attributes:
        public: The 1568-byte encapsulation key, what :func:`seal` needs.
        seed: The 64-byte private seed the pair derives from, what
            :func:`unseal` needs; ``None`` in a public-only key.
    """

    public: bytes
    seed: bytes | None = field(repr=False)


def new_seal_key() -> SealKey:
    """Return a new ML-KEM-1024 key pair.

    Raises:
        Unavailable: ``cryptography`` here has no ML-KEM-1024 or no ML-DSA-87.
    """
    private = _post_quantum().new_kem_key()
    return SealKey(private.public_key().public_bytes_raw(), private.private_bytes_raw())


def seal(public: bytes, plaintext: bytes, context: bytes) -> bytes:
    """Seal *plaintext* so that only the private seed of *public* opens it.

    Whoever has *public* can seal, so a sealed object does not say who made
    it; :func:`sign` it where that matters.  Two seals of one plaintext
    differ.

    Args:
        public: A raw 1568-byte ML-KEM-1024 public key (``SealKey.public``).
        plaintext: The bytes to protect, at most ``2**31 - 1`` of them.
        context: What the object is; :func:`unseal` needs the same value.

    Returns:
        The sealed object, 1593 bytes longer than *plaintext*.

    Raises:
        Unavailable: ``cryptography`` here has no ML-KEM-1024 or no ML-DSA-87.
        ValueError: *public* is not an ML-KEM-1024 public key, or
            *plaintext* is too long.
    """
    post_quantum = _post_quantum()
    _require_fits(plaintext)
    recipient = post_quantum.kem_public(public)
    return _SEALED + post_quantum.suite.encrypt(plaintext, recipient, info=context)


def unseal(key: SealKey, sealed: bytes, context: bytes) -> bytes:
    """Return the plaintext that :func:`seal` sealed to *key* under *context*.

    Args:
        key: The key pair whose public half the object was sealed to.
        sealed: What :func:`seal` returned.
        context: The context given to :func:`seal`.

    Raises:
        Unavailable: ``cryptography`` here has no ML-KEM-1024 or no ML-DSA-87.
        ValueError: *key* has no private seed, or its seed is not the one of
            its public half.
        Tampered: *sealed* is not an object sealed to *key* under *context*,
            or it was altered since.
    """
    post_quantum = _post_quantum()
    private = _private_key(key, post_quantum.kem_private)
    body = _body(sealed, _SEALED, _KEM_CIPHERTEXT_SIZE + _TAG_SIZE)
    try:
        return post_quantum.suite.decrypt(body, private, info=context)
    except InvalidTag:
        raise Tampered("the sealed object does not open with this key and context") from None


def _segments(pieces: Iterable[Buffer], size: int) -> Iterator[tuple[bytes, bool]]:
    """Yield the bytes of *pieces* in segments of *size* bytes, each with whether it is the last.

    The last segment holds what is left, from one byte to *size* bytes, and
    nothing only if *pieces* hold nothing.  So a full segment is kept back
    until a byte after it shows that it is not the last.  A piece is taken
    apart where it lies: what is kept of the pieces is one segment at
    most, however large they are.
    """
    segment = bytearray()
    for piece in pieces:
        rest = memoryview(piece).cast("B")
        while len(segment) + len(rest) > size:
            room = size - len(segment)
            segment += rest[:room]
            rest = rest[room:]
            yield bytes(segment), False
            segment.clear()
        segment += rest
    yield bytes(segment), True


def _segment_nonce(index: int, last: bool) -> bytes:
    """Return the nonce of segment *index* of a stream, which says whether it is the *last*."""
    return index.to_bytes(_NONCE_SIZE - 1, "big") + bytes([last])


def seal_stream(public: bytes, chunks: Iterable[bytes], context: bytes) -> Iterator[bytes]:
    """Seal the bytes of *chunks*, however many: only the private seed of *public* opens them.

    What :func:`seal` is for an object that fits in memory, for one of any
    size: the plaintext is taken a chunk at a time and the sealed stream is
    given out a piece at a time, so besides the chunk in turn no more than
    a few segments of 64 KiB are in memory, whatever the total and however
    large the chunks.  How the chunks divide the plaintext makes no
    difference to what is sealed.  As with :func:`seal`,
    whoever has *public* can seal, and two seals of one plaintext differ.
    The stream is longer than the plaintext by 1634 bytes and 16 for each
    segment.  The top of this module says what it is made of.

    Nothing is done before the first piece is asked for: what this raises,
    it raises then.

    Args:
        public: A raw 1568-byte ML-KEM-1024 public key (``SealKey.public``).
        chunks: The plaintext in order, in pieces of any sizes.
        context: What the stream is; :func:`unseal_stream` needs the same value.

    Yields:
        The sealed stream in order: its first 1634 bytes, then a piece for each segment.

    Raises:
        Unavailable: ``cryptography`` here has no ML-KEM-1024 or no ML-DSA-87.
        ValueError: *public* is not an ML-KEM-1024 public key.
    """
    content_key = secrets.token_bytes(_KEY_SIZE)
    aes = AESGCM(content_key)
    yield _STREAM + seal(public, content_key, _STREAM + context)
    for index, (segment, last) in enumerate(_segments(chunks, _SEGMENT_SIZE)):
        yield aes.encrypt(_segment_nonce(index, last), segment, context)


def _head_and_rest(pieces: Iterable[Buffer]) -> tuple[bytes, Iterator[Buffer]]:
    """Return the head of the sealed stream in *pieces*, and the pieces of what follows it.

    The head is shorter than ``_STREAM_HEAD_SIZE`` if the stream is.  Of
    the pieces only the head is copied, and none is held once it was read.
    """
    rest = iter(pieces)
    head = bytearray()
    for piece in rest:
        view = memoryview(piece).cast("B")
        room = _STREAM_HEAD_SIZE - len(head)
        head += view[:room]
        if len(head) == _STREAM_HEAD_SIZE:
            return bytes(head), itertools.chain([view[room:]], rest)
    return bytes(head), rest


def _content_cipher(key: SealKey, head: bytes, context: bytes) -> AESGCM:
    """Return AES-256-GCM under the content key of the sealed stream that starts with *head*.

    Raises:
        Tampered: *head* is not the start of a stream sealed to *key* under
            *context*, or the stream ends before its content key does.
    """
    if len(head) < _STREAM_HEAD_SIZE or not head.startswith(_STREAM):
        raise Tampered(f"not a {SUITE} stream, or not a whole one")
    return AESGCM(unseal(key, head[len(_STREAM) :], _STREAM + context))


def _open_segment(aes: AESGCM, index: int, last: bool, segment: bytes, context: bytes) -> bytes:
    """Return the plaintext of *segment*, number *index* of a sealed stream and its *last* or not.

    Raises:
        Tampered: The segment is not that one of the stream of *aes* and
            *context*, or it is an empty last segment after others, which
            :func:`seal_stream` does not make.
    """
    if last and index and len(segment) == _TAG_SIZE:
        raise Tampered("the sealed stream ends with an empty segment")
    try:
        return aes.decrypt(_segment_nonce(index, last), segment, context)
    except InvalidTag:
        raise Tampered("the sealed stream does not open with this key and context") from None


def unseal_stream(key: SealKey, pieces: Iterable[bytes], context: bytes) -> Iterator[bytes]:
    """Open the stream that :func:`seal_stream` sealed to *key* under *context*, piece by piece.

    The plaintext is given out a segment at a time, each only once it was
    found authentic and in its place, and besides the piece in turn no
    more than a few segments are in memory.  How *pieces* divide the
    stream makes no difference, however large they are.

    What was given out before a :class:`Tampered` is plaintext that was
    sealed, in order and from the start, but maybe not all of it: only a
    stream that was read to its end without one is whole.  What cannot be
    taken back (a file under its final name) has to wait for that end.

    Nothing is done before the first piece is asked for: what this raises,
    it raises then or later.

    Args:
        key: The key pair whose public half the stream was sealed to.
        pieces: What :func:`seal_stream` gave out, in order, in pieces of any sizes.
        context: The context given to :func:`seal_stream`.

    Yields:
        The plaintext in order: a piece for each segment, of 64 KiB each but the last.

    Raises:
        Unavailable: ``cryptography`` here has no ML-KEM-1024 or no ML-DSA-87.
        ValueError: *key* has no private seed, or its seed is not the one of
            its public half.
        Tampered: *pieces* are not a stream sealed to *key* under *context*,
            or it was altered since: a byte changed, a segment moved,
            repeated or left out, the end cut off, or something added.
    """
    head, sealed = _head_and_rest(pieces)
    aes = _content_cipher(key, head, context)
    for index, (segment, last) in enumerate(_segments(sealed, _SEGMENT_SIZE + _TAG_SIZE)):
        yield _open_segment(aes, index, last, segment, context)


@dataclass(frozen=True)
class SignKey:
    """An ML-DSA-87 key pair, or its public half alone.

    Both fields are raw bytes that can be stored as they are and passed back
    in.  ``repr`` leaves the seed out so that it does not end up in a log.

    Attributes:
        public: The 2592-byte verification key, what :func:`verify` needs.
        seed: The 32-byte private seed the pair derives from, what
            :func:`sign` needs; ``None`` in a public-only key.
    """

    public: bytes
    seed: bytes | None = field(repr=False)

    @functools.cached_property
    def _private(self) -> mldsa.MLDSA87PrivateKey:
        """The private key the seed expands to, expanded once for this object.

        Expanding the seed takes 0.3 ms, a third of a signature.  A key
        that signs more than once (a machine's own, in every handshake
        of a machine link) keeps what its seed expanded to for as long
        as the object itself is kept, and no longer.

        Raises:
            Unavailable: ``cryptography`` here has no ML-KEM-1024 or no ML-DSA-87.
            ValueError: As :func:`_private_key`.
        """
        return _private_key(self, _post_quantum().dsa_private)


def new_sign_key() -> SignKey:
    """Return a new ML-DSA-87 key pair.

    Raises:
        Unavailable: ``cryptography`` here has no ML-KEM-1024 or no ML-DSA-87.
    """
    private = _post_quantum().new_dsa_key()
    return SignKey(private.public_key().public_bytes_raw(), private.private_bytes_raw())


def sign(key: SignKey, message: bytes, context: bytes) -> bytes:
    """Return the ML-DSA-87 signature of *message* under *context* by *key*.

    Signing is randomised: two signatures of one message differ and both
    verify.  The bytes that are signed are given at the top of this module.

    Args:
        key: The key pair to sign with.
        message: The bytes to sign, of any length.
        context: What the message is; :func:`verify` needs the same value.

    Returns:
        The 4627-byte signature.

    Raises:
        Unavailable: ``cryptography`` here has no ML-KEM-1024 or no ML-DSA-87.
        ValueError: *key* has no private seed, or its seed is not the one of
            its public half.
    """
    return key._private.sign(_signed_bytes(message, context))


def verify(public: bytes, message: bytes, signature: bytes, context: bytes) -> bool:
    """Return whether *signature* signs *message* under *context* for *public*.

    Args:
        public: A raw 2592-byte ML-DSA-87 public key (``SignKey.public``).
        message: The bytes that were signed.
        signature: What :func:`sign` returned.
        context: The context given to :func:`sign`.

    Returns:
        ``True`` only if the private seed of *public* signed exactly this
        message under exactly this context.  Everything else is ``False``,
        also a *public* or a *signature* that is not one at all.

    Raises:
        Unavailable: ``cryptography`` here has no ML-KEM-1024 or no ML-DSA-87.
    """
    dsa_public = _post_quantum().dsa_public
    try:
        dsa_public(public).verify(signature, _signed_bytes(message, context))
    except (ValueError, InvalidSignature):
        return False
    return True


class Cipher:
    """AES-256-GCM under one secret key, keyed once for the many objects of one purpose.

    :func:`encrypt` and :func:`decrypt` key the cipher anew for every
    object.  A channel that seals one short message after the other
    under the same key keeps one of these per direction instead: keying
    was a third of what a short message cost to seal.  The objects are
    those of :func:`encrypt`, and either opens what the other made.
    """

    def __init__(self, key: bytes) -> None:
        """Key the cipher.

        Args:
            key: 32 secret bytes.

        Raises:
            ValueError: *key* is not 32 bytes long.
        """
        self._aes = _aes(key)

    def encrypt(self, plaintext: bytes, context: bytes) -> bytes:
        """Encrypt *plaintext* under the key of this cipher, as :func:`encrypt` does.

        Args:
            plaintext: The bytes to protect, at most ``2**31 - 1`` of them.
            context: What the object is; :meth:`decrypt` needs the same value.

        Returns:
            The encrypted object, 37 bytes longer than *plaintext*.

        Raises:
            ValueError: *plaintext* is too long.
        """
        _require_fits(plaintext)
        nonce = secrets.token_bytes(_NONCE_SIZE)
        return _ENCRYPTED + nonce + self._aes.encrypt(nonce, plaintext, context)

    def decrypt(self, sealed: bytes, context: bytes) -> bytes:
        """Return the plaintext of *sealed*, encrypted under the key of this cipher and *context*.

        Args:
            sealed: What :meth:`encrypt` or :func:`encrypt` returned.
            context: The context it was encrypted with.

        Raises:
            Tampered: *sealed* is not an object encrypted under this
                key and *context*, or it was altered since.
        """
        body = _body(sealed, _ENCRYPTED, _NONCE_SIZE + _TAG_SIZE)
        try:
            return self._aes.decrypt(body[:_NONCE_SIZE], body[_NONCE_SIZE:], context)
        except InvalidTag:
            raise Tampered("the encrypted object does not open with this key and context") from None


def encrypt(key: bytes, plaintext: bytes, context: bytes) -> bytes:
    """Encrypt *plaintext* with AES-256-GCM under the secret *key*.

    Each call draws a new random 96-bit nonce, so two encryptions of one
    plaintext differ.  With random nonces one key is good for ``2**32``
    calls (SP 800-38D, section 8.3); give each purpose a key of its own
    (:func:`derive_key`).

    Args:
        key: 32 secret bytes.
        plaintext: The bytes to protect, at most ``2**31 - 1`` of them.
        context: What the object is; :func:`decrypt` needs the same value.

    Returns:
        The encrypted object, 37 bytes longer than *plaintext*.

    Raises:
        ValueError: *key* is not 32 bytes long, or *plaintext* is too long.
    """
    return Cipher(key).encrypt(plaintext, context)


def decrypt(key: bytes, sealed: bytes, context: bytes) -> bytes:
    """Return the plaintext that :func:`encrypt` encrypted under *key* and *context*.

    Args:
        key: The 32 secret bytes given to :func:`encrypt`.
        sealed: What :func:`encrypt` returned.
        context: The context given to :func:`encrypt`.

    Raises:
        ValueError: *key* is not 32 bytes long.
        Tampered: *sealed* is not an object encrypted under *key* and
            *context*, or it was altered since.
    """
    return Cipher(key).decrypt(sealed, context)


def derive_key(secret: bytes, context: bytes) -> bytes:
    """Return the 32-byte key that HKDF-SHA384 derives from *secret* for *context*.

    One secret and one context always give the same key, and another context
    gives an unrelated one, so one secret can serve several purposes.  The
    secret has to be unguessable itself (a seed, a key, a token): this is
    not a password hash.

    Raises:
        ValueError: *secret* is empty.
    """
    if not secret:
        raise ValueError("a key cannot be derived from an empty secret")
    hkdf = HKDF(algorithm=hashes.SHA384(), length=_KEY_SIZE, salt=None, info=context)
    return hkdf.derive(secret)

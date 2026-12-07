# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Local certificate authority behind the webapp's always-on TLS.

Browsers warned about the auto-generated certificate for two reasons:
nothing trusted its issuer, and the LAN address (``https://<lan-ip>:PORT``)
was not in its Subject Alternative Name at all, so even a manually trusted
copy still failed on the LAN URL.  This module removes both causes while
keeping TLS on:

* ``ca.pem`` / ``ca-key.pem`` — a root CA generated once per machine and
  kept stable across server-certificate renewals.  Trusting ``ca.pem``
  once (``kiss-web --trust-ca``, see :mod:`kiss.server.tls_trust`, or the
  ``/ca.crt`` download on a phone) silences the warning for every future
  server certificate issued here.
* ``cert.pem`` / ``key.pem`` — the server certificate the daemon presents,
  signed by that CA, whose SAN lists ``localhost``, the hostname, the
  loopback addresses and the machine's current LAN IPs.  It is re-issued
  whenever it is missing, expiring, not issued by the current CA, or
  lacks a current LAN IP.

The server certificate follows the constraints Apple documents for
locally trusted certificates (validity at most 825 days, a SAN, the
``serverAuth`` extended key usage, an RSA >= 2048 or ECC key, SHA-2
signature); Safari and iOS refuse certificates that violate them even
when the root is trusted.  Every key made here is ECDSA P-384 and signs
with SHA-384: the strongest pair browsers accept in a certificate (CNSA
1.0; no browser takes an ML-DSA certificate yet).  Generating one takes
milliseconds, so re-issuing the server certificate on a LAN IP change
never stalls the daemon (an RSA key generation would hold the GIL for a
noticeable fraction of a second).  A CA or a certificate that an earlier
version made with a P-256 key stays in use until it is renewed for
another reason: replacing a CA would undo the trust of every browser and
enrolled machine.  Such a CA goes on signing with SHA-256, the hash that
belongs to its curve.  The CA carries a Common Name because iOS lists
trusted roots by it under Settings > General > About > Certificate Trust
Settings.

:func:`apply_tls_policy` is the TLS policy of every first-party
connection (the daemon's listener, its local clients, machine links,
the requests to the KISS relay): the one place that names a TLS version,
a key-exchange group or a cipher suite.
"""

from __future__ import annotations

import datetime
import ipaddress
import logging
import os
import re
import socket
import ssl
from collections.abc import Iterable
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.asymmetric.types import PrivateKeyTypes
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from kiss.core.brand import PRODUCT_NAME
from kiss.core.utils import atomic_write_text

logger = logging.getLogger(__name__)

CA_CERT_FILE = "ca.pem"
CA_KEY_FILE = "ca-key.pem"
SERVER_CERT_FILE = "cert.pem"
SERVER_KEY_FILE = "key.pem"
CLIENT_CERT_FILE = "client.pem"
CLIENT_KEY_FILE = "client-key.pem"
TRUSTED_CLIENTS_DIR = "trusted-clients"
"""Subdirectory of the TLS directory holding the CAs of enrolled machine links.

Every ``*.pem`` file in it is a CA certificate whose client certificates
the daemon admits as a machine link (:mod:`kiss.agents.sorcar.machines`):
``/machine add user@host`` on the other machine writes its CA here over
ssh.  Deleting a file revokes that machine at its next connection."""
TLS_LOCK_FILE = ".tls.lock"
"""Lock file (in the TLS directory) serialising every writer of the directory."""
TLS_LOCK_TIMEOUT_S = 30.0
"""Upper bound on waiting for a sibling process that holds :data:`TLS_LOCK_FILE`
(issuing a certificate takes well under a second)."""

CA_VALIDITY_DAYS = 3650
# Apple rejects TLS server certificates valid for more than 825 days,
# whatever root they chain to (support.apple.com/en-us/103769).
SERVER_CERT_VALIDITY_DAYS = 820
RENEWAL_THRESHOLD_DAYS = 30

TLS_GROUPS = "MLKEM1024:SecP384r1MLKEM1024/X25519MLKEM768/secp384r1"
"""The key-exchange groups of a first-party TLS context, most wanted first.

In the syntax of OpenSSL 3.5: ``/`` separates classes of preference.  The
first class is ML-KEM-1024 alone and with P-384 (CNSA 2.0); then the
X25519 and ML-KEM-768 hybrid, the post-quantum group browsers offer; then
P-384 for a peer that knows no ML-KEM at all.  A server takes a group of
the first class the client lists, asking the client for another key share
when it sent none for it (one more round trip), so two endpoints that
both know ML-KEM-1024 always use it.  A client sends its one key share
for the first group.  A peer that offers X25519 or P-256 only is refused."""

TLS_SUITES = "TLS_AES_256_GCM_SHA384"
"""The TLS 1.3 cipher suites of a first-party TLS context: the one of CNSA."""

_CA_COMMON_NAME_PREFIX = f"{PRODUCT_NAME} Local CA"
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?$")


def apply_tls_policy(ctx: ssl.SSLContext) -> ssl.SSLContext:
    """Bring *ctx* to the TLS policy of first-party connections and return it.

    TLS 1.3 becomes the oldest version *ctx* speaks, for a server and for
    a client context alike.  Where the interpreter can name them (Python
    3.15: ``SSLContext.set_ciphersuites`` and ``set_groups``) the TLS 1.3
    suites become :data:`TLS_SUITES` and the key-exchange groups
    :data:`TLS_GROUPS`.  An OpenSSL that does not know the groups (before
    3.5) keeps its own, and so does every older Python, whose ``ssl``
    module cannot name a group: OpenSSL 3.5 then offers and prefers the
    X25519 and ML-KEM-768 hybrid with ``TLS_AES_256_GCM_SHA384`` by
    itself.  Nothing *ctx* already refuses is admitted.

    Args:
        ctx: A context that connects two parts of KISS.  Not one that
            dials an outside server: one that offers X25519 or P-256 only
            would be refused.

    Returns:
        *ctx*.
    """
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    set_suites = getattr(ctx, "set_ciphersuites", None)
    if set_suites:
        set_suites(TLS_SUITES)
    set_groups = getattr(ctx, "set_groups", None)
    if set_groups:
        try:
            set_groups(TLS_GROUPS)
        except ssl.SSLError:
            logger.debug("This OpenSSL knows no ML-KEM group; its own groups stay", exc_info=True)
    return ctx


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


def _host_label() -> str:
    """Return this machine's hostname when it is a usable DNS label, else ''."""
    host = socket.gethostname().strip().rstrip(".")
    return host if _HOSTNAME_RE.match(host) and len(host) <= 253 else ""


def _host_or_localhost() -> str:
    """Return :func:`_host_label`, or ``localhost`` when the hostname is no label."""
    return _host_label() or "localhost"


def _subject(common_name: str) -> x509.Name:
    """Return the subject name of a certificate this module issues."""
    return x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, common_name),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, PRODUCT_NAME),
    ])


def _write_private_key(path: Path, key: ec.EllipticCurvePrivateKey | rsa.RSAPrivateKey) -> None:
    """Write *key* as PEM to *path*, mode 0600, atomically replacing any old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        logger.debug("Could not chmod 0700 on %s", path.parent, exc_info=True)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    atomic_write_text(path, pem.decode("ascii"), mode=0o600)


def _write_certificate(path: Path, cert: x509.Certificate) -> None:
    """Write *cert* as PEM to *path*, atomically replacing any old file.

    ``ca.pem`` is read without the TLS lock by the ``/ca.crt`` handler
    and by every local client building its trust store, so the file is
    staged and renamed into place rather than truncated and refilled.
    """
    atomic_write_text(
        path, cert.public_bytes(serialization.Encoding.PEM).decode("ascii"),
        create_mode=0o644,
    )


def _load_certificate(path: Path) -> x509.Certificate:
    return x509.load_pem_x509_certificate(path.read_bytes())


def _generate_key() -> ec.EllipticCurvePrivateKey:
    """Return a new private key for a certificate this module issues: ECDSA P-384."""
    return ec.generate_private_key(ec.SECP384R1())


def _signing_hash(key: ec.EllipticCurvePrivateKey) -> hashes.SHA256 | hashes.SHA384:
    """Return the hash *key* signs a certificate with: SHA-384.

    SHA-256 for the P-256 key of a CA that an earlier version made: the
    hash that belongs to that curve, and what every certificate of that
    CA was signed with so far.
    """
    return hashes.SHA256() if isinstance(key.curve, ec.SECP256R1) else hashes.SHA384()


def generate_local_ca(
    ca_cert_path: Path, ca_key_path: Path,
) -> tuple[x509.Certificate, ec.EllipticCurvePrivateKey]:
    """Generate the machine-local root CA (ECDSA P-384 with SHA-384, 10 years).

    The Common Name embeds the hostname so a phone that trusts CAs from
    several machines can tell them apart.  ``pathlen 0`` means the CA
    can only sign end-entity certificates, never further CAs.  The key
    is written before the certificate so a crash in between leaves a
    mismatched pair that :func:`ensure_local_tls_pair` detects and
    regenerates.

    Args:
        ca_cert_path: Where to write the PEM CA certificate (0644).
        ca_key_path: Where to write the PEM CA private key (0600).

    Returns:
        The generated CA certificate and private key, in that order.
    """
    key = _generate_key()
    name = _subject(f"{_CA_COMMON_NAME_PREFIX} {_host_or_localhost()}"[:64])
    now = _now()
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=CA_VALIDITY_DAYS))
        .add_extension(
            x509.BasicConstraints(ca=True, path_length=0), critical=True,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(key.public_key()),
            critical=False,
        )
        .sign(key, _signing_hash(key))
    )
    _write_private_key(ca_key_path, key)
    _write_certificate(ca_cert_path, cert)
    return cert, key


def server_cert_names(
    extra_ips: Iterable[str] = (),
) -> tuple[list[str], list[ipaddress.IPv4Address | ipaddress.IPv6Address]]:
    """Return the (DNS names, IP addresses) the server certificate must cover.

    Args:
        extra_ips: Additional IP addresses (the host's LAN IPs); strings
            that do not parse as IP addresses are skipped.

    Returns:
        DNS names: ``localhost``, ``*.local``, the hostname and
        ``<hostname>.local`` when the hostname is a valid label.  IPs:
        ``127.0.0.1``, ``::1`` and the parsed *extra_ips*, deduplicated
        in order.
    """
    dns_names = ["localhost", "*.local"]
    host = _host_label()
    if host:
        dns_names.append(host)
        if "." not in host:
            dns_names.append(f"{host}.local")
    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [
        ipaddress.IPv4Address("127.0.0.1"),
        ipaddress.IPv6Address("::1"),
    ]
    for raw in extra_ips:
        try:
            addr = ipaddress.ip_address(raw)
        except ValueError:
            continue
        if addr not in ips:
            ips.append(addr)
    return dns_names, ips


def issue_server_cert(
    cert_path: Path,
    key_path: Path,
    ca_cert: x509.Certificate,
    ca_key: ec.EllipticCurvePrivateKey,
    dns_names: list[str],
    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address],
) -> None:
    """Issue the server certificate signed by the local CA.

    ECDSA P-384 key, 820-day validity, ``digitalSignature`` key usage
    (RFC 5480 forbids ``keyEncipherment`` on EC keys), ``serverAuth``
    extended key usage, SAN listing *dns_names* and *ips* (see
    :func:`server_cert_names`).  The key is written before the
    certificate (see :func:`generate_local_ca` for why).

    Args:
        cert_path: Where to write the PEM server certificate.
        key_path: Where to write the PEM server private key (0600).
        ca_cert: The CA certificate to chain to.
        ca_key: The CA private key that signs the certificate.
        dns_names: DNS names for the SAN; the first is the Common Name.
        ips: IP addresses for the SAN.
    """
    san = x509.SubjectAlternativeName(
        [x509.DNSName(n) for n in dns_names] + [x509.IPAddress(ip) for ip in ips],
    )
    issue_leaf(
        cert_path, key_path, ca_cert, ca_key, _generate_key(), dns_names[0],
        ExtendedKeyUsageOID.SERVER_AUTH, san,
    )


def issue_leaf[Key: (ec.EllipticCurvePrivateKey, rsa.RSAPrivateKey)](
    cert_path: Path,
    key_path: Path,
    ca_cert: x509.Certificate,
    ca_key: ec.EllipticCurvePrivateKey,
    key: Key,
    common_name: str,
    extended_key_usage: x509.ObjectIdentifier,
    san: x509.SubjectAlternativeName | None = None,
    content_commitment: bool = False,
) -> tuple[x509.Certificate, Key]:
    """Write an end-entity certificate for *key* signed by the CA, and *key* (key file first).

    Valid for :data:`SERVER_CERT_VALIDITY_DAYS`, with the
    ``digitalSignature`` key usage and one extended key usage.  The CA
    signs with SHA-384 (SHA-256 while its key is still a P-256 key of an
    earlier version).

    Args:
        cert_path: Where to write the PEM certificate.
        key_path: Where to write the PEM private key (0600).
        ca_cert: The CA certificate to chain to.
        ca_key: The CA private key that signs the certificate.
        key: The certificate's new private key.
        common_name: The subject's Common Name.
        extended_key_usage: The purpose the certificate is issued for.
        san: The subject alternative names, for a certificate that has any.
        content_commitment: Set the ``contentCommitment`` key usage too
            (a certificate that signs documents).

    Returns:
        The certificate and *key*, in that order.
    """
    subject = _subject(common_name)
    now = _now()
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=SERVER_CERT_VALIDITY_DAYS))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=content_commitment,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([extended_key_usage]), critical=False)
    )
    if san is not None:
        builder = builder.add_extension(san, critical=False)
    cert = (
        builder
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, _signing_hash(ca_key))
    )
    _write_private_key(key_path, key)
    _write_certificate(cert_path, cert)
    return cert, key


def _expiring(cert: x509.Certificate) -> bool:
    """Return True when *cert* has expired or expires within :data:`RENEWAL_THRESHOLD_DAYS`."""
    return cert.not_valid_after_utc - _now() <= datetime.timedelta(days=RENEWAL_THRESHOLD_DAYS)


def current_cert_and_key(
    cert_path: Path, key_path: Path, issuer: x509.Certificate | None = None,
) -> tuple[x509.Certificate, PrivateKeyTypes] | None:
    """Return the certificate and key at the paths when they need no re-issue, else ``None``.

    Current means: both files exist, parse and match, the certificate's
    validity has started (a pair made while the clock ran ahead is one
    clients reject as not yet valid) and is not ending within
    :data:`RENEWAL_THRESHOLD_DAYS` and, when *issuer* is given, *issuer*
    signed it.  The caller checks that the key is of the type it issues.
    """
    if not cert_path.is_file() or not key_path.is_file():
        return None
    try:
        cert = _load_certificate(cert_path)
        key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        if issuer is not None:
            cert.verify_directly_issued_by(issuer)
    except Exception:
        return None
    if (
        cert.not_valid_before_utc > _now()
        or _expiring(cert)
        or cert.public_key() != key.public_key()
    ):
        return None
    return cert, key


def _current_pair(
    cert_path: Path, key_path: Path, issuer: x509.Certificate | None = None,
) -> tuple[x509.Certificate, ec.EllipticCurvePrivateKey] | None:
    """:func:`current_cert_and_key` for the pairs this module issues, whose keys are EC keys."""
    pair = current_cert_and_key(cert_path, key_path, issuer)
    if pair is None or not isinstance(pair[1], ec.EllipticCurvePrivateKey):
        return None
    return pair[0], pair[1]


def server_cert_is_current(
    cert_path: Path,
    key_path: Path,
    ca_cert: x509.Certificate,
    dns_names: list[str],
    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address],
) -> bool:
    """Return True when the server certificate needs no re-issue.

    The certificate is current when it and its key exist and match, it is
    not expiring within :data:`RENEWAL_THRESHOLD_DAYS`, *ca_cert* signed
    it, and its SAN covers every name in *dns_names* and every address
    in *ips* (as computed by :func:`server_cert_names`).

    Args:
        cert_path: PEM server certificate.
        key_path: PEM server private key.
        ca_cert: The CA certificate the server cert must chain to.
        dns_names: DNS names that must be in the SAN.
        ips: IP addresses that must be in the SAN.
    """
    pair = _current_pair(cert_path, key_path, ca_cert)
    if pair is None:
        return False
    try:
        san = pair[0].extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return False
    have_dns = set(san.get_values_for_type(x509.DNSName))
    have_ips = set(san.get_values_for_type(x509.IPAddress))
    return set(dns_names) <= have_dns and set(ips) <= have_ips


def ensure_local_ca(tls_dir: Path) -> tuple[x509.Certificate, ec.EllipticCurvePrivateKey]:
    """Return the loaded CA pair of *tls_dir*, generating the CA when unusable.

    A regenerated CA must be trusted again by every browser and machine
    that trusted the old one, so replacing an existing (expiring or
    unusable) CA is logged as a warning.  The caller holds the TLS lock
    (or, for a throwaway directory of its own, needs none).

    Args:
        tls_dir: The directory holding ``ca.pem`` / ``ca-key.pem``.

    Returns:
        The CA certificate and its private key, in that order.
    """
    ca_cert_path, ca_key_path = tls_dir / CA_CERT_FILE, tls_dir / CA_KEY_FILE
    pair = _current_pair(ca_cert_path, ca_key_path)
    if pair is not None:
        return pair
    if ca_cert_path.exists():
        logger.warning(
            "Local CA in %s is expiring or unusable; generating a new "
            "one — browsers that trusted the old CA must trust the new "
            "one (kiss-web --trust-ca)", tls_dir,
        )
    else:
        logger.info("Generating local TLS certificate authority in %s", tls_dir)
    return generate_local_ca(ca_cert_path, ca_key_path)


def ensure_local_client_pair(tls_dir: Path) -> tuple[Path, Path]:
    """Make ``tls_dir`` hold a usable CA and a current client certificate.

    Like :func:`ensure_local_tls_pair` for the certificate the daemon
    presents as a machine link: the CA is generated when unusable, the
    client certificate re-issued when missing, mismatched, expiring or
    not signed by the current CA.  The caller holds the TLS lock.

    Args:
        tls_dir: Directory holding the PEM files.

    Returns:
        ``(cert_path, key_path)`` of the client certificate to present.
    """
    ca_cert, ca_key = ensure_local_ca(tls_dir)
    cert_path, key_path = tls_dir / CLIENT_CERT_FILE, tls_dir / CLIENT_KEY_FILE
    if _current_pair(cert_path, key_path, ca_cert) is None:
        logger.info("Issuing the machine-link client certificate in %s", tls_dir)
        # Same shape as the server certificate, with the clientAuth
        # extended key usage and no SAN; its Common Name names this host.
        # A remote daemon admits it once the local CA is in its
        # TRUSTED_CLIENTS_DIR.
        issue_leaf(
            cert_path, key_path, ca_cert, ca_key, _generate_key(),
            f"{PRODUCT_NAME} machine link {_host_or_localhost()}"[:64],
            ExtendedKeyUsageOID.CLIENT_AUTH,
        )
    return cert_path, key_path


def trusted_client_cas(trusted_dir: Path) -> list[tuple[str, bytes]]:
    """Return the ``(name, PEM)`` of every enrolled client CA in *trusted_dir*.

    One entry per ``*.pem`` file (its stem is the name), in name order;
    a missing directory yields ``[]`` and an unreadable file is skipped.
    """
    try:
        paths = sorted(p for p in trusted_dir.iterdir() if p.suffix == ".pem" and p.is_file())
    except OSError:
        return []
    cas: list[tuple[str, bytes]] = []
    for path in paths:
        try:
            cas.append((path.stem, path.read_bytes()))
        except OSError:
            logger.debug("Cannot read %s", path, exc_info=True)
    return cas


def enrolled_client_ca(peer_cert_der: bytes, trusted_dir: Path) -> str:
    """Return the name of the enrolled CA that issued the peer certificate, or ''.

    The TLS layer already verified the chain; this re-checks the leaf's
    signature against the CA files that are in *trusted_dir* NOW, so a
    machine whose file was deleted is refused at its next handshake
    even though the live SSL context still trusts its CA.

    Args:
        peer_cert_der: The peer's leaf certificate in DER form.
        trusted_dir: The :data:`TRUSTED_CLIENTS_DIR` directory.
    """
    try:
        leaf = x509.load_der_x509_certificate(peer_cert_der)
        extensions = leaf.extensions
    except Exception:  # not a certificate, or one whose extensions do not parse
        return ""
    try:
        if extensions.get_extension_for_class(x509.BasicConstraints).value.ca:
            return ""  # a CA certificate (the enrolled one itself) is not a client
    except x509.ExtensionNotFound:
        pass
    for name, pem in trusted_client_cas(trusted_dir):
        try:
            leaf.verify_directly_issued_by(x509.load_pem_x509_certificate(pem))
        except Exception:
            continue
        return name
    return ""


def ca_label(ca_cert_path: Path) -> str:
    """Return a file-name label for the CA: ``<host>-<8 hex of its fingerprint>``.

    The name a remote daemon stores this daemon's CA under in its
    :data:`TRUSTED_CLIENTS_DIR`: readable (``gpu-box-1a2b3c4d``), and
    unique per CA so a regenerated CA enrols as a new file.
    """
    return f"{_host_or_localhost()}-{_ca_digest(ca_cert_path)[:4].hex()}"


def ensure_local_tls_pair(
    tls_dir: Path, lan_ips: Iterable[str] = (),
) -> tuple[Path, Path]:
    """Make ``tls_dir`` hold a usable CA and a current server certificate.

    Generates the CA when it is missing, mismatched or expiring (a fresh
    CA must be trusted again; a warning says so), then re-issues the
    server certificate when :func:`server_cert_is_current` says it is
    stale.  The caller serialises concurrent callers (the daemon holds
    ``.tls.lock``).

    Args:
        tls_dir: Directory holding the four PEM files.
        lan_ips: The host's current LAN IP addresses.

    Returns:
        ``(cert_path, key_path)`` of the server certificate to load.
    """
    ca_cert, ca_key = ensure_local_ca(tls_dir)
    cert_path = tls_dir / SERVER_CERT_FILE
    key_path = tls_dir / SERVER_KEY_FILE
    lan_ips = list(lan_ips)
    dns_names, ips = server_cert_names(lan_ips)
    if not server_cert_is_current(cert_path, key_path, ca_cert, dns_names, ips):
        logger.info(
            "Issuing TLS server certificate in %s for LAN IPs %s",
            tls_dir, sorted(lan_ips),
        )
        issue_server_cert(cert_path, key_path, ca_cert, ca_key, dns_names, ips)
    return cert_path, key_path


def _ca_digest(ca_cert_path: Path) -> bytes:
    """Return the SHA-256 fingerprint bytes of the certificate at *ca_cert_path*."""
    return _load_certificate(ca_cert_path).fingerprint(hashes.SHA256())


def ca_fingerprint(ca_cert_path: Path) -> str:
    """Return the SHA-256 fingerprint of the CA certificate as ``AA:BB:...``.

    Shown next to the download link so a user can compare it with what the
    phone displays before trusting the certificate.
    """
    return ":".join(f"{b:02X}" for b in _ca_digest(ca_cert_path))


def ca_common_name(ca_cert_path: Path) -> str:
    """Return the CA certificate's Common Name (its display name in trust UIs)."""
    cert = _load_certificate(ca_cert_path)
    attrs = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    return str(attrs[0].value) if attrs else _CA_COMMON_NAME_PREFIX

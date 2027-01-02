"""Shared protocol constants, manifest validation, and length-framed hashing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import struct

SCHEMA_MANIFEST = "halomesh.stream.manifest.v1"
SCHEMA_VERDICT = "halomesh.stream.verdict.v1"

MAGIC = b"HMSV1\x00\x00\x00"
DOMAIN_HISTORY = b"halomesh.stream.history.v1\x00"
DOMAIN_PREFIX = b"halomesh.stream.prefix.v1\x00"

TAG_HISTORY = 0x48
TAG_PAIR = 0x50
TAG_RECORD = 0x52
TAG_ALIGNED = 0x41
TAG_SINGLE = 0x53
KNOWN_TAGS = frozenset(
    (TAG_HISTORY, TAG_PAIR, TAG_RECORD, TAG_ALIGNED, TAG_SINGLE)
)

TOLERANCE = 1e-6

MAX_VOCAB = 2_000_000
MAX_OUTPUT_POSITIONS = 1_000_000
MAX_REPEATS = 4_096
MAX_HISTORIES = 4_096
MAX_TOKENS = 1_000_000
MAX_ID_LEN = 4_096
MAX_ID_BYTES = MAX_ID_LEN * 4
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


class InvalidEvidence(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class HistorySpec:
    history_id: str
    id_bytes: bytes
    token_count: int
    history_sha256: str


@dataclass(frozen=True)
class Manifest:
    vocab_size: int
    output_positions: int
    repeats: int
    arms: tuple[str, str]
    histories: tuple[HistorySpec, ...]


def _manifest_error():
    raise InvalidEvidence("invalid_manifest")


def _keys(obj, required):
    if type(obj) is not dict:
        _manifest_error()
    if any(type(key) is not str for key in obj):
        _manifest_error()
    if set(obj) != set(required):
        _manifest_error()
    return obj


def _int(value, low, high):
    if type(value) is not int or not (low <= value <= high):
        _manifest_error()
    return value


def _identity(value):
    if type(value) is not str:
        _manifest_error()
    if not (1 <= len(value) <= MAX_ID_LEN) or not value.strip() or "\x00" in value:
        _manifest_error()
    encoded = value.encode("utf-8")
    if len(encoded) > MAX_ID_BYTES:
        _manifest_error()
    return value, encoded


def validate_manifest(raw):
    manifest = _keys(
        raw,
        ("schema", "vocab_size", "output_positions", "repeats", "arms", "histories"),
    )
    if manifest["schema"] != SCHEMA_MANIFEST or type(manifest["schema"]) is not str:
        _manifest_error()
    vocab_size = _int(manifest["vocab_size"], 1, MAX_VOCAB)
    output_positions = _int(manifest["output_positions"], 1, MAX_OUTPUT_POSITIONS)
    repeats = _int(manifest["repeats"], 1, MAX_REPEATS)

    arms_raw = manifest["arms"]
    if type(arms_raw) is not list or len(arms_raw) != 2:
        _manifest_error()
    arms = []
    for arm in arms_raw:
        arms.append(_identity(arm)[0])
    if arms[0] == arms[1]:
        _manifest_error()

    histories_raw = manifest["histories"]
    if type(histories_raw) is not list or not (1 <= len(histories_raw) <= MAX_HISTORIES):
        _manifest_error()
    histories = []
    seen_ids = set()
    seen_digests = set()
    for item in histories_raw:
        entry = _keys(item, ("history_id", "token_count", "history_sha256"))
        history_id, id_bytes = _identity(entry["history_id"])
        token_count = _int(entry["token_count"], 1, MAX_TOKENS)
        digest = entry["history_sha256"]
        if type(digest) is not str or not DIGEST_RE.fullmatch(digest):
            _manifest_error()
        if history_id in seen_ids or digest in seen_digests:
            _manifest_error()
        seen_ids.add(history_id)
        seen_digests.add(digest)
        histories.append(
            HistorySpec(
                history_id=history_id,
                id_bytes=id_bytes,
                token_count=token_count,
                history_sha256=digest,
            )
        )
    return Manifest(
        vocab_size=vocab_size,
        output_positions=output_positions,
        repeats=repeats,
        arms=(arms[0], arms[1]),
        histories=tuple(histories),
    )


def _reject_constant(_token):
    raise InvalidEvidence("non_finite_number")


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InvalidEvidence("duplicate_json_key")
        result[key] = value
    return result


def load_manifest(path):
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_MANIFEST_BYTES + 1)
    except OSError:
        raise InvalidEvidence("manifest_read_error")
    if len(raw) > MAX_MANIFEST_BYTES:
        raise InvalidEvidence("manifest_too_large")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise InvalidEvidence("invalid_manifest")
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except InvalidEvidence:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError):
        raise InvalidEvidence("invalid_manifest")
    return validate_manifest(parsed)


def new_history_hasher(id_bytes: bytes, token_count: int):
    hasher = hashlib.sha256()
    hasher.update(DOMAIN_HISTORY)
    hasher.update(struct.pack(">I", len(id_bytes)))
    hasher.update(id_bytes)
    hasher.update(struct.pack(">Q", token_count))
    return hasher


def history_digest(history_id: str, token_ids):
    id_bytes = history_id.encode("utf-8")
    hasher = new_history_hasher(id_bytes, len(token_ids))
    for token in token_ids:
        hasher.update(struct.pack(">I", token))
    return hasher.hexdigest()


def prefix_key_iter(history_sha256: str, completion_tokens):
    hasher = hashlib.sha256()
    hasher.update(DOMAIN_PREFIX)
    hasher.update(bytes.fromhex(history_sha256))
    for position, token in enumerate(completion_tokens):
        marker = hasher.copy()
        marker.update(struct.pack(">I", position))
        yield marker.digest()
        hasher.update(struct.pack(">I", token))

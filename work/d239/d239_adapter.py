#!/usr/bin/env python3
"""D239 read-only eligibility adapter for an independent terminal observer.

The local attempt directory is untrusted. The observer ledger is a separate
append-only JSONL hash chain. A result is eligible only when the ledger is valid
and holds a terminal close that binds the exact local attempt bytes, metadata,
original pins, epoch and prerequisite chain. No network, service or key is used.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

OBSERVER_ID = "d239-observer"
ALLOWED_ARMS = ("y12", "c13")
ORIGINAL_PINS = {
    "manifest": "2f07c1410d6db603d6e3354d0fad0a1a25e02b93c3fbf2229ae8e9cebd29689f",
    "rules": "5c4093aebbce40a34b8f163a3ce103a574804092d14f91d15b44ed430fa316c8",
    "events": "98144eaef0ad50ebc344cadb815d2447e078c10e89709aa81e5d62c6a692f03d",
    "vendor": "b8699c87ed3aea79f044ce4094c243a1e82eb14bded3631d5b9f594c696f6586",
    "y12": "50422c5448f029e3f25bc9b2fed4052a5daf6935cd968c91401e0501092a824e",
}
EVIDENCE_SCHEMA = "d239-attempt/1"
LEDGER_SCHEMA = "d239-observer-record/1"
RESULT_CLAIMS = {
    "status": "synthetic_only",
    "authorized": False,
    "hardware_speed": None,
    "primary": False,
    "evidence_level": "L2",
}
EVIDENCE_KEYS = frozenset({"schema", "controller_id", "attempt_id", "arm", "epoch",
                           "pins", "prerequisites", "previous_cut", "result"})
METADATA_KEYS = frozenset({"controller_id", "attempt_id", "arm", "epoch", "pins",
                           "prerequisites", "previous_cut"})
COMMON_LEDGER_KEYS = frozenset({"schema", "seq", "prev", "observer_id", "kind",
                                "controller_id", "attempt_id", "arm", "epoch", "pins",
                                "prerequisites", "previous_cut"})
KIND_KEYS = {
    "open": frozenset(),
    "interrupt": frozenset({"stage", "artifact_digest"}),
    "close": frozenset({"artifact_digest", "evidence_digest"}),
}
INTERRUPT_STAGES = ("open", "stage", "ready", "start", "evidence", "drain", "detail",
                    "end", "completed", "rollback", "restored", "readback", "sealed")
IDENTITY_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
ZERO_DIGEST = "0" * 64
MAX_LEDGER_BYTES = 262144
MAX_EVIDENCE_BYTES = 262144
MAX_JOURNAL_BYTES = 262144
MAX_RECORD_BYTES = 1024
MAX_RECORDS = 256


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def strict_loads(raw):
    """JSON with no duplicate keys and no nonfinite numbers."""
    def pairs_hook(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate key")
            out[key] = value
        return out

    def constant(name):
        raise ValueError("nonfinite number %s" % (name,))

    return json.loads(raw, object_pairs_hook=pairs_hook, parse_constant=constant)


def is_int(value):
    return type(value) is int


def is_hex64(value):
    return (type(value) is str and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def valid_identity(value):
    return (type(value) is str and 1 <= len(value) <= 64
            and all(c in IDENTITY_CHARS for c in value))


def strict_equal(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(strict_equal(left[k], right[k]) for k in left)
    if type(left) is list:
        return len(left) == len(right) and all(
            strict_equal(a, b) for a, b in zip(left, right))
    if type(left) is float:
        return math.isfinite(left) and left == right
    return left == right


def digest_dir(directory):
    """Digest every file path and byte in the attempt directory."""
    base = Path(directory)
    digest = hashlib.sha256()
    for path in sorted(base.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(base)).encode("utf-8") + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return digest.digest()


def metadata_problems(metadata, expected_pins=ORIGINAL_PINS):
    out = []
    if type(metadata) is not dict or set(metadata) != METADATA_KEYS:
        return ["attempt metadata is not the closed shape"]
    for key in ("controller_id", "attempt_id"):
        if not valid_identity(metadata[key]):
            out.append("%s is not a bounded identity token" % key)
    if metadata["arm"] not in ALLOWED_ARMS:
        out.append("arm is not allowed")
    epoch = metadata["epoch"]
    if not is_int(epoch) or not 0 < epoch < 2 ** 63:
        out.append("epoch is not a positive integer")
    if not strict_equal(metadata["pins"], expected_pins):
        out.append("pins are not the exact original pins")
    prerequisites = metadata["prerequisites"]
    if type(prerequisites) is not list:
        out.append("prerequisites is not a list")
    elif is_int(epoch) and epoch == 1:
        if prerequisites:
            out.append("epoch 1 must not carry prerequisites")
        if metadata["previous_cut"] is not None:
            out.append("epoch 1 must not carry a previous cut")
    else:
        if len(prerequisites) != 1 or not is_hex64(prerequisites[0]):
            out.append("epoch above 1 needs exactly one prerequisite digest")
        if not is_hex64(metadata["previous_cut"]):
            out.append("epoch above 1 needs a previous cut digest")
    return out


def evidence_problems(evidence, expected_metadata=None, expected_pins=ORIGINAL_PINS):
    out = []
    if type(evidence) is not dict or set(evidence) != EVIDENCE_KEYS:
        return ["local evidence is not the closed shape"]
    if evidence["schema"] != EVIDENCE_SCHEMA:
        out.append("local evidence schema is not %s" % EVIDENCE_SCHEMA)
    metadata = {key: evidence[key] for key in METADATA_KEYS}
    out.extend(metadata_problems(metadata, expected_pins))
    if not strict_equal(evidence["result"], RESULT_CLAIMS):
        out.append("local evidence result claims are not the fixture claims")
    if expected_metadata is not None:
        for key in METADATA_KEYS:
            if not strict_equal(evidence[key], expected_metadata[key]):
                out.append("local evidence %s does not match the requested metadata" % key)
    return out


def _record_lines(records):
    return [canonical_json(record) + b"\n" for record in records]


def build_attempt_records(evidence, evidence_bytes):
    """The one exact local journal shape derived from the sealed evidence."""
    epoch = evidence["epoch"]
    proof = []
    if epoch > 1:
        prerequisite = evidence["prerequisites"][0]
        previous_cut = evidence["previous_cut"]
        for stage in ("recover", "verify_base"):
            for rank in (0, 1, 2):
                proof.append([stage, epoch - 1, prerequisite, previous_cut, epoch, rank,
                              "base"])
    pins_digest = sha256_bytes(canonical_json(evidence["pins"]))
    head = [
        ["open", evidence["controller_id"], evidence["attempt_id"], evidence["arm"],
         epoch, pins_digest, list(evidence["prerequisites"])],
        ["stage", 0], ["stage", 1], ["stage", 2],
        ["ready", 0], ["ready", 1], ["ready", 2],
        ["start", "native", "armor", "isolated"],
    ]
    root = sha256_bytes(b"".join(_record_lines(proof + head)) + evidence_bytes)
    tail = [
        ["evidence", sha256_bytes(evidence_bytes), len(evidence_bytes)],
        ["drain", root, True, 2, 4, len(evidence_bytes)],
        ["detail", root, 0, 2],
        ["detail", root, 1, 2],
        ["end", root, 2, 0, 0, 0, 0],
        ["completed", root, 2],
        ["rollback", root, "base"],
        ["restored", root, 0, "base"],
        ["restored", root, 1, "base"],
        ["restored", root, 2, "base"],
        ["readback", root, 0, "base"],
        ["readback", root, 1, "base"],
        ["readback", root, 2, "base"],
        ["sealed", root],
        ["close", root, "synthetic_only"],
    ]
    return proof + head + tail


def _bounded_file(path, limit, label):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        return None, "%s is missing or not a regular file" % label
    size = path.stat().st_size
    if not 0 < size <= limit:
        return None, "%s size is out of bounds" % label
    return path.read_bytes(), None


def _inventory_problems(attempt_dir):
    base = Path(attempt_dir)
    if base.is_symlink() or not base.is_dir():
        return ["attempt directory is missing or not a directory"]
    out = []
    seen = set()
    for path in base.rglob("*"):
        if path.is_symlink():
            out.append("attempt directory holds a symlink")
            continue
        if path.is_file():
            seen.add(str(path.relative_to(base)))
    if seen != {"attempt.jsonl", "evidence.json"}:
        out.append("attempt directory inventory is not exactly evidence and journal")
    return out


def read_local_evidence(attempt_dir):
    raw, error = _bounded_file(Path(attempt_dir) / "evidence.json", MAX_EVIDENCE_BYTES,
                               "local evidence")
    if error:
        return None, None, [error]
    try:
        evidence = strict_loads(raw)
    except (ValueError, RecursionError):
        return None, raw, ["local evidence is not strict JSON"]
    return evidence, raw, []


def local_attempt_problems(attempt_dir, expected_metadata=None,
                           expected_pins=ORIGINAL_PINS):
    out = _inventory_problems(attempt_dir)
    evidence, evidence_bytes, errors = read_local_evidence(attempt_dir)
    if errors:
        return out + errors
    out.extend(evidence_problems(evidence, expected_metadata, expected_pins))
    raw, error = _bounded_file(Path(attempt_dir) / "attempt.jsonl", MAX_JOURNAL_BYTES,
                               "local journal")
    if error:
        return out + [error]
    if len(raw) > MAX_JOURNAL_BYTES or raw.count(b"\n") > MAX_RECORDS:
        return out + ["local journal is out of bounds"]
    expected = _record_lines(build_attempt_records(evidence, evidence_bytes))
    lines = raw.splitlines(keepends=True)
    if len(lines) != len(expected):
        out.append("local journal holds %d records, expected %d"
                   % (len(lines), len(expected)))
        return out
    for index, (got, want) in enumerate(zip(lines, expected)):
        if got != want:
            out.append("local journal record %d does not match the sealed chain" % index)
            break
    return out


def interrupted_attempt_problems(attempt_dir, metadata, expected_stage=None,
                                 expected_pins=ORIGINAL_PINS):
    out = _inventory_problems(attempt_dir)
    evidence, evidence_bytes, errors = read_local_evidence(attempt_dir)
    if errors:
        return out + errors, None, None
    out.extend(evidence_problems(evidence, metadata, expected_pins))
    raw, error = _bounded_file(Path(attempt_dir) / "attempt.jsonl", MAX_JOURNAL_BYTES,
                               "local journal")
    if error:
        return out + [error], None, None
    if raw.count(b"\n") > MAX_RECORDS:
        return out + ["local journal is out of bounds"], None, None
    lines = raw.splitlines(keepends=True)
    if not lines:
        return out + ["local journal is empty"], None, None
    try:
        marker = strict_loads(lines[-1])
    except (ValueError, RecursionError):
        return out + ["local interruption marker is not strict JSON"], None, None
    if (type(marker) is not list or len(marker) != 5
            or marker[0] != "attempt_interrupted" or marker[1] not in INTERRUPT_STAGES
            or not is_int(marker[2]) or marker[3] != metadata["controller_id"]
            or marker[4] != metadata["attempt_id"]):
        return out + ["local interruption marker is not the closed shape"], None, None
    expected = _record_lines(build_attempt_records(evidence, evidence_bytes))
    prefix_count = marker[2]
    stage = marker[1]
    if not 1 <= prefix_count <= len(expected) - 1:
        out.append("interruption boundary is outside the append chain")
    elif lines[:-1] != expected[:prefix_count]:
        out.append("interrupted local journal is not an exact chain prefix")
    else:
        label = strict_loads(expected[prefix_count - 1])[0]
        if stage != label:
            out.append("interruption stage does not name the last appended record")
    if expected_stage is not None and stage != expected_stage:
        out.append("interruption stage is not the requested stage")
    return out, stage, prefix_count


def parse_ledger_bytes(raw, expected_observer_id=OBSERVER_ID,
                       expected_pins=ORIGINAL_PINS):
    """Parse and fully validate the observer hash chain. Returns records, digests, errors."""
    if type(raw) is not bytes or not raw:
        return [], [], ["observer ledger is empty"]
    if len(raw) > MAX_LEDGER_BYTES:
        return [], [], ["observer ledger size is out of bounds"]
    lines = raw.splitlines(keepends=True)
    if len(lines) > MAX_RECORDS:
        return [], [], ["observer ledger record count is out of bounds"]
    records, digests, errors = [], [], []
    for index, line in enumerate(lines):
        if not line.endswith(b"\n") or len(line) > MAX_RECORD_BYTES:
            errors.append("observer ledger record %d is torn or out of bounds" % index)
            return [], [], errors
        try:
            record = strict_loads(line)
        except (ValueError, RecursionError):
            errors.append("observer ledger record %d is not strict JSON" % index)
            return [], [], errors
        if type(record) is not dict:
            errors.append("observer ledger record %d is not an object" % index)
            return [], [], errors
        kind = record.get("kind")
        if kind not in KIND_KEYS:
            errors.append("observer ledger record %d has an unknown kind" % index)
            return [], [], errors
        if set(record) != COMMON_LEDGER_KEYS | KIND_KEYS[kind]:
            errors.append("observer ledger record %d is not the closed schema" % index)
            return [], [], errors
        if record["schema"] != LEDGER_SCHEMA:
            errors.append("observer ledger record %d has the wrong schema" % index)
        if not is_int(record["seq"]) or record["seq"] != index:
            errors.append("observer ledger record %d has a non-consecutive sequence" % index)
        want_prev = ZERO_DIGEST if index == 0 else digests[-1]
        if record["prev"] != want_prev:
            errors.append("observer ledger record %d does not chain to its predecessor" % index)
        if record["observer_id"] != expected_observer_id:
            errors.append("observer ledger record %d has a foreign observer identity" % index)
        metadata = {key: record[key] for key in METADATA_KEYS}
        for problem in metadata_problems(metadata, expected_pins):
            errors.append("observer ledger record %d: %s" % (index, problem))
        if kind == "interrupt":
            if record["stage"] not in INTERRUPT_STAGES:
                errors.append("observer ledger record %d has an unknown interruption stage"
                              % index)
            if not is_hex64(record["artifact_digest"]):
                errors.append("observer ledger record %d has a bad artifact digest" % index)
        if kind == "close":
            if not is_hex64(record["artifact_digest"]):
                errors.append("observer ledger record %d has a bad artifact digest" % index)
            if not is_hex64(record["evidence_digest"]):
                errors.append("observer ledger record %d has a bad evidence digest" % index)
        if errors:
            return [], [], errors[:12]
        records.append(record)
        digests.append(sha256_bytes(line))

    states = {}
    seen_controllers, seen_attempts, consumed = set(), set(), set()
    digest_to_index = {digest: index for index, digest in enumerate(digests)}
    for index, record in enumerate(records):
        key = (record["controller_id"], record["attempt_id"])
        if record["kind"] == "open":
            if record["controller_id"] in seen_controllers:
                errors.append("controller identity was reused at record %d" % index)
            if record["attempt_id"] in seen_attempts:
                errors.append("attempt identity was reused at record %d" % index)
            seen_controllers.add(record["controller_id"])
            seen_attempts.add(record["attempt_id"])
            if record["epoch"] > 1:
                prerequisite = record["prerequisites"][0]
                pred_index = digest_to_index.get(prerequisite)
                if pred_index is None or pred_index >= index:
                    errors.append("record %d names a prerequisite that is not earlier" % index)
                else:
                    pred = records[pred_index]
                    if pred["kind"] != "interrupt":
                        errors.append("record %d prerequisite is not an observed interruption"
                                      % index)
                    if pred["arm"] != record["arm"] or not strict_equal(pred["pins"],
                                                                       record["pins"]):
                        errors.append("record %d prerequisite has a different arm or pins"
                                      % index)
                    if pred["epoch"] != record["epoch"] - 1:
                        errors.append("record %d prerequisite epoch is not epoch minus one"
                                      % index)
                    if pred.get("artifact_digest") != record["previous_cut"]:
                        errors.append("record %d previous cut is not the predecessor digest"
                                      % index)
                if prerequisite in consumed:
                    errors.append("record %d replays a consumed prerequisite" % index)
                consumed.add(prerequisite)
            states[key] = {"open": record, "terminal": None}
        else:
            state = states.get(key)
            if state is None:
                errors.append("record %d has no opening record" % index)
                continue
            if state["terminal"] is not None:
                errors.append("record %d follows an existing terminal record" % index)
                continue
            opened = state["open"]
            for field in ("arm", "epoch", "pins", "prerequisites", "previous_cut"):
                if not strict_equal(record[field], opened[field]):
                    errors.append("record %d changes %s from its open record" % (index, field))
            state["terminal"] = record["kind"]
        if len(errors) >= 12:
            break
    return records, digests, errors[:12]


def read_ledger(ledger_path, expected_observer_id=OBSERVER_ID,
                expected_pins=ORIGINAL_PINS):
    path = Path(ledger_path)
    if path.is_symlink() or not path.is_file():
        return [], [], ["observer ledger is missing or not a regular file"]
    raw = path.read_bytes()
    return parse_ledger_bytes(raw, expected_observer_id, expected_pins)


def evaluate_attempt(attempt_dir, ledger_path, expected_observer_id=OBSERVER_ID,
                     expected_pins=ORIGINAL_PINS, expect_arm=None, expect_epoch=None,
                     expect_controller_id=None, expect_attempt_id=None):
    """Return eligible only for a complete local attempt with a matching observer close."""
    attempt_dir = Path(attempt_dir)
    records, digests, ledger_errors = read_ledger(ledger_path, expected_observer_id,
                                                  expected_pins)
    if ledger_errors:
        return {"eligible": False, "reasons": ["ledger: " + r for r in ledger_errors]}

    evidence, evidence_bytes, errors = read_local_evidence(attempt_dir)
    if errors:
        return {"eligible": False, "reasons": ["local: " + r for r in errors]}
    reasons = ["local: " + r for r in evidence_problems(evidence, None, expected_pins)]
    if expect_arm is not None and not strict_equal(evidence["arm"], expect_arm):
        reasons.append("local: arm is not the expected arm")
    if expect_epoch is not None and not strict_equal(evidence["epoch"], expect_epoch):
        reasons.append("local: epoch is not the expected epoch")
    if expect_controller_id is not None and not strict_equal(
            evidence["controller_id"], expect_controller_id):
        reasons.append("local: controller identity is not the expected identity")
    if expect_attempt_id is not None and not strict_equal(
            evidence["attempt_id"], expect_attempt_id):
        reasons.append("local: attempt identity is not the expected identity")
    if reasons:
        return {"eligible": False, "reasons": reasons}

    metadata = {key: evidence[key] for key in METADATA_KEYS}
    matching = [(index, record) for index, record in enumerate(records)
                if record["controller_id"] == evidence["controller_id"]
                and record["attempt_id"] == evidence["attempt_id"]]
    opens = [(i, r) for i, r in matching if r["kind"] == "open"]
    terminals = [(i, r) for i, r in matching if r["kind"] in ("interrupt", "close")]
    if len(opens) != 1:
        return {"eligible": False, "reasons": ["ledger: attempt has no unique open record"]}
    if not terminals:
        return {"eligible": False, "reasons": ["ledger: attempt has no terminal close"]}
    if len(terminals) != 1 or terminals[0][1]["kind"] != "close":
        return {"eligible": False,
                "reasons": ["ledger: observer terminal record is not a close"]}
    open_index, open_record = opens[0]
    close_index, close_record = terminals[0]
    for label, record in (("open", open_record), ("close", close_record)):
        for field in ("arm", "epoch", "pins", "prerequisites", "previous_cut"):
            if not strict_equal(record[field], metadata[field]):
                reasons.append("ledger: %s record %s does not match local evidence"
                               % (label, field))
    if close_index <= open_index:
        reasons.append("ledger: close record does not follow its open record")

    local_errors = local_attempt_problems(attempt_dir, metadata, expected_pins)
    reasons.extend("local: " + problem for problem in local_errors)
    if reasons:
        return {"eligible": False, "reasons": reasons}

    artifact_digest = digest_dir(attempt_dir).hex()
    evidence_digest = sha256_bytes(evidence_bytes)
    if close_record["artifact_digest"] != artifact_digest:
        reasons.append("ledger: close artifact digest does not match local attempt bytes")
    if close_record["evidence_digest"] != evidence_digest:
        reasons.append("ledger: close evidence digest does not match local evidence")

    if evidence["epoch"] > 1:
        prerequisite = evidence["prerequisites"][0]
        pred_index = next((i for i, d in enumerate(digests) if d == prerequisite), None)
        if pred_index is None:
            reasons.append("ledger: prerequisite record is absent")
        else:
            pred = records[pred_index]
            if pred["kind"] != "interrupt":
                reasons.append("ledger: prerequisite is not an observed interruption")
            if pred["epoch"] != evidence["epoch"] - 1:
                reasons.append("ledger: prerequisite epoch is not epoch minus one")
            if pred["arm"] != evidence["arm"]:
                reasons.append("ledger: prerequisite arm differs")
            if not strict_equal(pred["pins"], evidence["pins"]):
                reasons.append("ledger: prerequisite pins differ")
            if pred.get("artifact_digest") != evidence["previous_cut"]:
                reasons.append("ledger: prerequisite artifact digest differs from previous cut")
            if pred_index >= open_index:
                reasons.append("ledger: prerequisite does not precede this open record")
        uses = sum(1 for r in records if r["kind"] == "open"
                   and prerequisite in r["prerequisites"])
        if uses != 1:
            reasons.append("ledger: prerequisite is consumed %d times" % uses)
    if reasons:
        return {"eligible": False, "reasons": reasons}
    return {
        "eligible": True,
        "reasons": [],
        "attempt": metadata,
        "close_digest": digests[close_index],
        "artifact_digest": artifact_digest,
    }

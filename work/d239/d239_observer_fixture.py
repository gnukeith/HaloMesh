#!/usr/bin/env python3
"""D239 offline observer fixture: local attempt writer and distinct observer ledger.

The local writer is intentionally untrusted: it can stop at any append boundary,
leave a torn line, fabricate a local close or write an interruption marker. The
observer is a separate append-only JSONL hash chain that validates every request
before writing. No network, service, key or external state is used.
"""
from __future__ import annotations

from pathlib import Path

import d239_adapter as A

ZERO_DIGEST = A.ZERO_DIGEST
INTERRUPT_STAGES = A.INTERRUPT_STAGES


class ObserverRefused(ValueError):
    def __init__(self, reasons):
        self.reasons = tuple(reasons)
        super().__init__("; ".join(self.reasons))


def make_metadata(controller_id, attempt_id, arm="y12", epoch=1, prerequisites=(),
                  previous_cut=None, pins=A.ORIGINAL_PINS):
    return {
        "controller_id": controller_id,
        "attempt_id": attempt_id,
        "arm": arm,
        "epoch": epoch,
        "pins": dict(pins),
        "prerequisites": list(prerequisites),
        "previous_cut": previous_cut,
    }


def _line(record):
    return A.canonical_json(record) + b"\n"


def _stage_prefix(evidence, full_records, stop_after):
    proof_len = 6 if evidence["epoch"] > 1 else 0
    if stop_after == "open":
        return proof_len + 1
    if stop_after == "start":
        return proof_len + 8
    if stop_after == "evidence":
        return proof_len + 10
    if stop_after == "sealed":
        return len(full_records) - 1
    raise ValueError("unknown stop stage %r" % (stop_after,))


def write_local_attempt(directory, metadata, stop_after=None, prefix_count=None,
                        interrupted=False, fabricate_close=False, torn=False):
    """Write a bounded local attempt at an exact append boundary."""
    problems = A.metadata_problems(metadata)
    if problems:
        raise ValueError("bad attempt metadata: %s" % "; ".join(problems))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    evidence = {"schema": A.EVIDENCE_SCHEMA, **metadata,
                "result": dict(A.RESULT_CLAIMS)}
    evidence_bytes = _line(evidence)
    full_records = A.build_attempt_records(evidence, evidence_bytes)
    full_lines = [_line(record) for record in full_records]
    if prefix_count is None and stop_after is not None:
        prefix_count = _stage_prefix(evidence, full_records, stop_after)
    if prefix_count is None:
        prefix_count = len(full_lines)
    if not 0 <= prefix_count <= len(full_lines):
        raise ValueError("prefix count is outside the append chain")
    if interrupted:
        if not 1 <= prefix_count <= len(full_lines) - 1:
            raise ValueError("an interruption needs a non-empty non-terminal prefix")
        label = A.strict_loads(full_lines[prefix_count - 1])[0]
        marker = ["attempt_interrupted", label, prefix_count,
                  metadata["controller_id"], metadata["attempt_id"]]
        lines = full_lines[:prefix_count] + [_line(marker)]
    elif fabricate_close:
        lines = full_lines[:prefix_count]
        if not lines or lines[-1] != full_lines[-1]:
            lines = lines + [full_lines[-1]]
    else:
        lines = full_lines[:prefix_count]
    if torn and lines:
        lines[-1] = lines[-1][:-3] if len(lines[-1]) > 4 else lines[-1][:1]
    (directory / "evidence.json").write_bytes(evidence_bytes)
    (directory / "attempt.jsonl").write_bytes(b"".join(lines))
    return {
        "directory": directory,
        "evidence": evidence,
        "evidence_bytes": evidence_bytes,
        "full_lines": full_lines,
        "prefix_count": prefix_count,
        "record_count": len(full_lines),
    }


class ObserverLedger:
    """Distinct observer writer. Only this class appends records in the fixture."""

    def __init__(self, path, observer_id=A.OBSERVER_ID, pins=A.ORIGINAL_PINS):
        self.path = Path(path)
        self.observer_id = observer_id
        self.pins = pins
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _current(self):
        if not self.path.exists():
            return [], [], b""
        raw = self.path.read_bytes()
        records, digests, errors = A.parse_ledger_bytes(raw, self.observer_id, self.pins)
        if errors:
            raise ObserverRefused(["observer ledger is invalid: " + e for e in errors])
        return records, digests, raw

    def _append(self, fields):
        records, digests, raw = self._current()
        record = {
            "schema": A.LEDGER_SCHEMA,
            "seq": len(records),
            "prev": ZERO_DIGEST if not digests else digests[-1],
            "observer_id": self.observer_id,
            **fields,
        }
        line = _line(record)
        new_raw = raw + line
        _, _, errors = A.parse_ledger_bytes(new_raw, self.observer_id, self.pins)
        if errors:
            raise ObserverRefused(errors)
        self.path.write_bytes(new_raw)
        return A.sha256_bytes(line)

    def append_open(self, metadata):
        problems = A.metadata_problems(metadata, self.pins)
        if problems:
            raise ObserverRefused(problems)
        fields = {key: metadata[key] for key in A.METADATA_KEYS}
        fields["pins"] = dict(metadata["pins"])
        fields["prerequisites"] = list(metadata["prerequisites"])
        fields["kind"] = "open"
        return self._append(fields)

    def append_interrupt(self, metadata, attempt_dir, stage=None):
        problems = A.metadata_problems(metadata, self.pins)
        if problems:
            raise ObserverRefused(problems)
        local_problems, actual_stage, _ = A.interrupted_attempt_problems(
            attempt_dir, metadata, stage, self.pins)
        if local_problems:
            raise ObserverRefused(local_problems)
        fields = {key: metadata[key] for key in A.METADATA_KEYS}
        fields["pins"] = dict(metadata["pins"])
        fields["prerequisites"] = list(metadata["prerequisites"])
        fields.update({
            "kind": "interrupt",
            "stage": actual_stage,
            "artifact_digest": A.digest_dir(attempt_dir).hex(),
        })
        return self._append(fields)

    def append_close(self, metadata, attempt_dir):
        problems = A.metadata_problems(metadata, self.pins)
        if problems:
            raise ObserverRefused(problems)
        local_problems = A.local_attempt_problems(attempt_dir, metadata, self.pins)
        if local_problems:
            raise ObserverRefused(local_problems)
        evidence_bytes = (Path(attempt_dir) / "evidence.json").read_bytes()
        fields = {key: metadata[key] for key in A.METADATA_KEYS}
        fields["pins"] = dict(metadata["pins"])
        fields["prerequisites"] = list(metadata["prerequisites"])
        fields.update({
            "kind": "close",
            "artifact_digest": A.digest_dir(attempt_dir).hex(),
            "evidence_digest": A.sha256_bytes(evidence_bytes),
        })
        return self._append(fields)

    def repair_torn_tail(self):
        """Drop only an incomplete final line left by an observer crash."""
        if not self.path.exists():
            return False
        raw = self.path.read_bytes()
        if not raw or raw.endswith(b"\n"):
            return False
        cut = raw.rfind(b"\n")
        self.path.write_bytes(raw[:cut + 1] if cut != -1 else b"")
        return True

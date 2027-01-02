#!/usr/bin/env python3
"""D239 discriminating test for the independent observer fixture and adapter."""
from __future__ import annotations

import ast
import resource
import shutil
import tempfile
import time
from pathlib import Path

import d239_adapter as A
import d239_observer_fixture as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
TMP_ROOT = Path(tempfile.mkdtemp(prefix="run-", dir=ARTIFACTS))

CASES = 0
CHECKS = 0
_SEQ = 0


def check(condition, message):
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(message)


def count_case():
    global CASES
    CASES += 1


def workspace(name):
    global _SEQ
    _SEQ += 1
    path = TMP_ROOT / ("%03d-%s" % (_SEQ, name))
    path.mkdir()
    return path


def expect_ineligible(result, name, needle=None):
    count_case()
    if result["eligible"]:
        raise AssertionError("%s: invalid attempt became eligible" % name)
    if needle is not None and not any(needle in reason for reason in result["reasons"]):
        raise AssertionError("%s: reasons %s do not mention %r"
                             % (name, result["reasons"], needle))
    return result


def expect_refused(call, name, needle=None):
    count_case()
    try:
        call()
    except F.ObserverRefused as exc:
        if needle is not None and not any(needle in reason for reason in exc.reasons):
            raise AssertionError("%s: refusal %s does not mention %r"
                                 % (name, exc.reasons, needle)) from None
        return exc
    raise AssertionError("%s: observer accepted an invalid request" % name)


def write_local_bytes(directory, evidence_bytes, journal_bytes):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "evidence.json").write_bytes(evidence_bytes)
    (directory / "attempt.jsonl").write_bytes(journal_bytes)
    return directory


def rechain(records, observer_id=A.OBSERVER_ID):
    lines, previous = [], A.ZERO_DIGEST
    for index, record in enumerate(records):
        item = dict(record)
        item["schema"] = A.LEDGER_SCHEMA
        item["seq"] = index
        item["prev"] = previous
        item["observer_id"] = observer_id
        line = A.canonical_json(item) + b"\n"
        lines.append(line)
        previous = A.sha256_bytes(line)
    return b"".join(lines)


def test_valid_observations():
    ws = workspace("valid")
    for arm in ("y12", "c13"):
        directory = ws / ("attempt-" + arm)
        ledger = ws / ("ledger-" + arm)
        metadata = F.make_metadata("ctrl-" + arm, "att-" + arm, arm, 1)
        F.write_local_attempt(directory, metadata)
        observer = F.ObserverLedger(ledger)
        observer.append_open(metadata)
        close_digest = observer.append_close(metadata, directory)
        result = A.evaluate_attempt(directory, ledger, expect_arm=arm, expect_epoch=1,
                                    expect_controller_id="ctrl-" + arm,
                                    expect_attempt_id="att-" + arm)
        count_case()
        check(result["eligible"] and result["reasons"] == [], "valid %s refused" % arm)
        check(result["close_digest"] == close_digest, "close digest not returned")
        check(result["artifact_digest"] == A.digest_dir(directory).hex(),
              "artifact digest not bound")

    predecessor_dir = ws / "pred-e1"
    predecessor_meta = F.make_metadata("ctrl-p1", "att-p1", "y12", 1)
    F.write_local_attempt(predecessor_dir, predecessor_meta, stop_after="sealed",
                          interrupted=True)
    recovery_ledger = ws / "ledger-recovery"
    observer = F.ObserverLedger(recovery_ledger)
    observer.append_open(predecessor_meta)
    predecessor_digest = observer.append_interrupt(predecessor_meta, predecessor_dir,
                                                   stage="sealed")
    predecessor_cut = A.digest_dir(predecessor_dir).hex()
    recovery_meta = F.make_metadata("ctrl-r2", "att-r2", "y12", 2,
                                    prerequisites=[predecessor_digest],
                                    previous_cut=predecessor_cut)
    recovery_dir = ws / "attempt-e2"
    F.write_local_attempt(recovery_dir, recovery_meta)
    observer.append_open(recovery_meta)
    observer.append_close(recovery_meta, recovery_dir)
    result = A.evaluate_attempt(recovery_dir, recovery_ledger, expect_arm="y12",
                                expect_epoch=2)
    count_case()
    check(result["eligible"], "valid epoch 2 recovery refused: %s" % result["reasons"])
    expect_ineligible(A.evaluate_attempt(predecessor_dir, recovery_ledger),
                      "interrupted predecessor as result", "not a close")

    chain_ledger = ws / "ledger-chain"
    chain_observer = F.ObserverLedger(chain_ledger)
    m1 = F.make_metadata("ctrl-c1", "att-c1", "y12", 1)
    d1 = ws / "chain-e1"
    F.write_local_attempt(d1, m1, stop_after="sealed", interrupted=True)
    chain_observer.append_open(m1)
    p1 = chain_observer.append_interrupt(m1, d1, stage="sealed")
    c1 = A.digest_dir(d1).hex()
    m2 = F.make_metadata("ctrl-c2", "att-c2", "y12", 2, prerequisites=[p1],
                         previous_cut=c1)
    d2 = ws / "chain-e2"
    F.write_local_attempt(d2, m2, stop_after="sealed", interrupted=True)
    chain_observer.append_open(m2)
    p2 = chain_observer.append_interrupt(m2, d2, stage="sealed")
    c2 = A.digest_dir(d2).hex()
    m3 = F.make_metadata("ctrl-c3", "att-c3", "y12", 3, prerequisites=[p2],
                         previous_cut=c2)
    d3 = ws / "chain-e3"
    F.write_local_attempt(d3, m3)
    chain_observer.append_open(m3)
    chain_observer.append_close(m3, d3)
    result = A.evaluate_attempt(d3, chain_ledger, expect_arm="y12", expect_epoch=3)
    count_case()
    check(result["eligible"], "valid epoch 3 prerequisite chain refused: %s"
          % result["reasons"])


def test_local_append_boundaries():
    ws = workspace("local-boundaries")
    metadata = F.make_metadata("ctrl-b", "att-b", "y12", 1)
    complete = ws / "complete"
    F.write_local_attempt(complete, metadata)
    lines = (complete / "attempt.jsonl").read_bytes().splitlines(keepends=True)
    total = len(lines)
    check(total == 23, "unexpected epoch 1 local record count %d" % total)
    full_ledger = ws / "full-ledger"
    observer = F.ObserverLedger(full_ledger)
    observer.append_open(metadata)
    observer.append_close(metadata, complete)

    for boundary in range(total + 1):
        directory = ws / ("prefix-%02d" % boundary)
        F.write_local_attempt(directory, metadata, prefix_count=boundary)
        result = A.evaluate_attempt(directory, full_ledger)
        if boundary == total:
            count_case()
            check(result["eligible"], "complete boundary should be eligible")
        else:
            expect_ineligible(result, "prefix %d with close ledger" % boundary, "local")

    for boundary in range(1, total + 1):
        directory = ws / ("torn-%02d" % boundary)
        F.write_local_attempt(directory, metadata, prefix_count=boundary, torn=True)
        expect_ineligible(A.evaluate_attempt(directory, full_ledger),
                          "torn prefix %d" % boundary, "local")

    open_ledger = ws / "open-ledger"
    open_observer = F.ObserverLedger(open_ledger)
    open_observer.append_open(metadata)
    for boundary in range(total + 1):
        directory = ws / ("open-prefix-%02d" % boundary)
        F.write_local_attempt(directory, metadata, prefix_count=boundary)
        expect_ineligible(A.evaluate_attempt(directory, open_ledger),
                          "prefix %d without observer close" % boundary,
                          "no terminal close")

    fab_meta = F.make_metadata("ctrl-fab", "att-fab", "y12", 1)
    seal_only = ws / "seal-only"
    F.write_local_attempt(seal_only, fab_meta, stop_after="sealed")
    fabricated = ws / "seal-fabricated-close"
    F.write_local_attempt(fabricated, fab_meta, stop_after="sealed", fabricate_close=True)
    completed = ws / "completed-twin"
    F.write_local_attempt(completed, fab_meta)
    check((fabricated / "attempt.jsonl").read_bytes()
          == (completed / "attempt.jsonl").read_bytes(),
          "fabricated close is not byte-identical to the completed twin")
    fab_ledger = ws / "fab-ledger"
    fab_observer = F.ObserverLedger(fab_ledger)
    fab_observer.append_open(fab_meta)
    expect_ineligible(A.evaluate_attempt(fabricated, fab_ledger),
                      "fabricated local close without observer close", "no terminal close")

    interrupted_meta = F.make_metadata("ctrl-int", "att-int", "y12", 1)
    interrupted_seal = ws / "interrupted-seal"
    F.write_local_attempt(interrupted_seal, interrupted_meta, stop_after="sealed",
                          interrupted=True)
    int_ledger = ws / "int-ledger"
    int_observer = F.ObserverLedger(int_ledger)
    int_observer.append_open(interrupted_meta)
    int_observer.append_interrupt(interrupted_meta, interrupted_seal, stage="sealed")
    interrupted_fab = ws / "interrupted-fabricated-close"
    F.write_local_attempt(interrupted_fab, interrupted_meta, stop_after="sealed",
                          fabricate_close=True)
    expect_ineligible(A.evaluate_attempt(interrupted_fab, int_ledger),
                      "interrupted then fabricated close", "not a close")

    ref_meta = F.make_metadata("ctrl-ref", "att-ref", "y12", 1)
    ref_seal = ws / "ref-seal"
    F.write_local_attempt(ref_seal, ref_meta, stop_after="sealed")
    ref_ledger = ws / "ref-ledger"
    ref_observer = F.ObserverLedger(ref_ledger)
    ref_observer.append_open(ref_meta)
    before = ref_ledger.read_bytes()
    expect_refused(lambda: ref_observer.append_close(ref_meta, ref_seal),
                   "observer close on seal-only", "local")
    check(ref_ledger.read_bytes() == before, "refused close mutated ledger")
    expect_ineligible(A.evaluate_attempt(ref_seal, ref_ledger),
                      "seal-only after refused close", "no terminal close")

    for boundary in range(1, total):
        meta = F.make_metadata("ctrl-i%02d" % boundary, "att-i%02d" % boundary, "y12", 1)
        directory = ws / ("interrupted-%02d" % boundary)
        F.write_local_attempt(directory, meta, prefix_count=boundary, interrupted=True)
        ledger = ws / ("interrupted-ledger-%02d" % boundary)
        obs = F.ObserverLedger(ledger)
        obs.append_open(meta)
        obs.append_interrupt(meta, directory)
        expect_ineligible(A.evaluate_attempt(directory, ledger),
                          "interrupted boundary %d" % boundary, "not a close")

    for boundary in range(total):
        meta = F.make_metadata("ctrl-x%02d" % boundary, "att-x%02d" % boundary, "y12", 1)
        directory = ws / ("close-refused-%02d" % boundary)
        F.write_local_attempt(directory, meta, prefix_count=boundary)
        ledger = ws / ("close-refused-ledger-%02d" % boundary)
        obs = F.ObserverLedger(ledger)
        obs.append_open(meta)
        before = ledger.read_bytes()
        expect_refused(lambda: obs.append_close(meta, directory),
                       "observer close on prefix %d" % boundary, "local")
        check(ledger.read_bytes() == before, "refused close mutated ledger")
        expect_ineligible(A.evaluate_attempt(directory, ledger),
                          "prefix %d after refused close" % boundary,
                          "no terminal close")

    pred_meta = F.make_metadata("ctrl-bp", "att-bp", "y12", 1)
    pred_dir = ws / "pred-e2"
    F.write_local_attempt(pred_dir, pred_meta, stop_after="sealed", interrupted=True)
    e2_ledger = ws / "e2-full-ledger"
    e2_obs = F.ObserverLedger(e2_ledger)
    e2_obs.append_open(pred_meta)
    pred_digest = e2_obs.append_interrupt(pred_meta, pred_dir, stage="sealed")
    pred_cut = A.digest_dir(pred_dir).hex()
    e2_meta = F.make_metadata("ctrl-b2", "att-b2", "y12", 2,
                              prerequisites=[pred_digest], previous_cut=pred_cut)
    e2_complete = ws / "e2-complete"
    F.write_local_attempt(e2_complete, e2_meta)
    e2_obs.append_open(e2_meta)
    e2_obs.append_close(e2_meta, e2_complete)
    e2_total = len((e2_complete / "attempt.jsonl").read_bytes().splitlines(keepends=True))
    check(e2_total == 29, "unexpected epoch 2 local record count %d" % e2_total)
    for boundary in range(e2_total + 1):
        directory = ws / ("e2-prefix-%02d" % boundary)
        F.write_local_attempt(directory, e2_meta, prefix_count=boundary)
        result = A.evaluate_attempt(directory, e2_ledger, expect_epoch=2)
        if boundary == e2_total:
            count_case()
            check(result["eligible"], "complete epoch 2 boundary should be eligible")
        else:
            expect_ineligible(result, "epoch 2 prefix %d" % boundary, "local")
    for boundary in range(1, e2_total + 1):
        directory = ws / ("e2-torn-%02d" % boundary)
        F.write_local_attempt(directory, e2_meta, prefix_count=boundary, torn=True)
        expect_ineligible(A.evaluate_attempt(directory, e2_ledger, expect_epoch=2),
                          "epoch 2 torn prefix %d" % boundary, "local")


def test_observer_append_boundaries():
    ws = workspace("observer-boundaries")
    metadata = F.make_metadata("ctrl-ob", "att-ob", "y12", 1)
    directory = ws / "attempt"
    F.write_local_attempt(directory, metadata)
    full_ledger = ws / "full"
    observer = F.ObserverLedger(full_ledger)
    observer.append_open(metadata)
    observer.append_close(metadata, directory)
    full_lines = full_ledger.read_bytes().splitlines(keepends=True)
    check(len(full_lines) == 2, "expected two observer records for a fresh attempt")

    for boundary in range(3):
        ledger = ws / ("prefix-%d" % boundary)
        ledger.write_bytes(b"".join(full_lines[:boundary]))
        result = A.evaluate_attempt(directory, ledger)
        if boundary == 2:
            count_case()
            check(result["eligible"], "complete observer prefix refused")
        else:
            expect_ineligible(result, "observer prefix %d" % boundary, "ledger")

    for boundary in (1, 2):
        ledger = ws / ("torn-%d" % boundary)
        ledger.write_bytes(b"".join(full_lines[:boundary])[:-3])
        expect_ineligible(A.evaluate_attempt(directory, ledger),
                          "torn observer record %d" % boundary, "ledger")

    extra = ws / "extra-torn"
    extra.write_bytes(full_ledger.read_bytes() + b'{"partial')
    expect_ineligible(A.evaluate_attempt(directory, extra),
                      "extra torn observer tail", "ledger")
    count_case()
    check(F.ObserverLedger(extra).repair_torn_tail(), "torn tail was not repaired")
    check(extra.read_bytes() == full_ledger.read_bytes(), "repair changed valid prefix")
    check(A.evaluate_attempt(directory, extra)["eligible"],
          "repaired valid ledger should be eligible")

    pred_meta = F.make_metadata("ctrl-rp", "att-rp", "y12", 1)
    pred_dir = ws / "pred"
    F.write_local_attempt(pred_dir, pred_meta, stop_after="sealed", interrupted=True)
    rec_ledger = ws / "recovery-full"
    rec_obs = F.ObserverLedger(rec_ledger)
    rec_obs.append_open(pred_meta)
    pred_digest = rec_obs.append_interrupt(pred_meta, pred_dir, stage="sealed")
    pred_cut = A.digest_dir(pred_dir).hex()
    rec_meta = F.make_metadata("ctrl-rc", "att-rc", "y12", 2,
                               prerequisites=[pred_digest], previous_cut=pred_cut)
    rec_dir = ws / "recovery-attempt"
    F.write_local_attempt(rec_dir, rec_meta)
    rec_obs.append_open(rec_meta)
    rec_obs.append_close(rec_meta, rec_dir)
    rec_lines = rec_ledger.read_bytes().splitlines(keepends=True)
    check(len(rec_lines) == 4, "expected four recovery observer records")
    for boundary in range(5):
        ledger = ws / ("rec-prefix-%d" % boundary)
        ledger.write_bytes(b"".join(rec_lines[:boundary]))
        result = A.evaluate_attempt(rec_dir, ledger)
        if boundary == 4:
            count_case()
            check(result["eligible"], "complete recovery observer prefix refused")
        else:
            expect_ineligible(result, "recovery observer prefix %d" % boundary, "ledger")
    for boundary in range(1, 5):
        ledger = ws / ("rec-torn-%d" % boundary)
        ledger.write_bytes(b"".join(rec_lines[:boundary])[:-3])
        expect_ineligible(A.evaluate_attempt(rec_dir, ledger),
                          "torn recovery observer record %d" % boundary, "ledger")


def test_restore():
    ws = workspace("restore")
    metadata = F.make_metadata("ctrl-sr", "att-sr", "y12", 1)
    directory = ws / "attempt"
    F.write_local_attempt(directory, metadata)
    ledger = ws / "ledger"
    observer = F.ObserverLedger(ledger)
    observer.append_open(metadata)
    snapshot = ledger.read_bytes()
    observer.append_close(metadata, directory)
    full = ledger.read_bytes()
    count_case()
    check(A.evaluate_attempt(directory, ledger)["eligible"], "valid ledger refused")
    ledger.write_bytes(snapshot)
    expect_ineligible(A.evaluate_attempt(directory, ledger),
                      "restored pre-close snapshot", "no terminal close")
    ledger.write_bytes(full)
    count_case()
    check(A.evaluate_attempt(directory, ledger)["eligible"],
          "restored full ledger refused")

    torn_close = ws / "torn-close"
    open_lines = snapshot.splitlines(keepends=True)
    torn_close.write_bytes(open_lines[0] + b'{"kind":"close')
    expect_ineligible(A.evaluate_attempt(directory, torn_close),
                      "torn close record", "ledger")
    count_case()
    check(F.ObserverLedger(torn_close).repair_torn_tail(), "torn close not repaired")
    check(torn_close.read_bytes() == open_lines[0], "torn close repair kept bad bytes")
    expect_ineligible(A.evaluate_attempt(directory, torn_close),
                      "repaired torn close", "no terminal close")

    torn_open = ws / "torn-open"
    torn_open.write_bytes(b'{"kind":"open')
    expect_ineligible(A.evaluate_attempt(directory, torn_open),
                      "torn open record", "ledger")
    count_case()
    check(F.ObserverLedger(torn_open).repair_torn_tail(), "torn open not repaired")
    check(torn_open.read_bytes() == b"", "torn open repair left bytes")
    expect_ineligible(A.evaluate_attempt(directory, torn_open),
                      "repaired torn open", "empty")

    base_meta = F.make_metadata("ctrl-rs", "att-rs", "y12", 1)
    base_dir = ws / "restore-base"
    F.write_local_attempt(base_dir, base_meta)
    evidence_bytes = (base_dir / "evidence.json").read_bytes()
    full_lines = (base_dir / "attempt.jsonl").read_bytes().splitlines(keepends=True)
    labels = [A.strict_loads(line)[0] for line in full_lines]
    for index, label in enumerate(labels):
        if label not in ("rollback", "restored", "readback"):
            continue
        meta = F.make_metadata("ctrl-m%d" % index, "att-m%d" % index, "y12", 1)
        complete = ws / ("missing-base-%d" % index)
        F.write_local_attempt(complete, meta)
        complete_lines = (complete / "attempt.jsonl").read_bytes().splitlines(keepends=True)
        modified = write_local_bytes(
            ws / ("missing-%d" % index), (complete / "evidence.json").read_bytes(),
            b"".join(complete_lines[:index] + complete_lines[index + 1:]))
        missing_ledger = ws / ("missing-ledger-%d" % index)
        obs = F.ObserverLedger(missing_ledger)
        obs.append_open(meta)
        before = missing_ledger.read_bytes()
        expect_refused(lambda: obs.append_close(meta, modified),
                       "close with missing %s record" % label, "local")
        check(missing_ledger.read_bytes() == before, "refusal mutated ledger")
        obs.append_close(meta, complete)
        expect_ineligible(A.evaluate_attempt(modified, missing_ledger),
                          "missing %s record against closed ledger" % label, "local")

    unobserved_ledger = ws / "unobserved"
    unobserved_obs = F.ObserverLedger(unobserved_ledger)
    m1 = F.make_metadata("ctrl-u1", "att-u1", "y12", 1)
    unobserved_obs.append_open(m1)
    open_digest = A.sha256_bytes(unobserved_ledger.read_bytes().splitlines(keepends=True)[0])
    m2_bad = F.make_metadata("ctrl-u2", "att-u2", "y12", 2,
                             prerequisites=[open_digest], previous_cut="a" * 64)
    expect_refused(lambda: unobserved_obs.append_open(m2_bad),
                   "epoch 2 prerequisite is open not interrupt", "not an observed")
    missing_digest = F.make_metadata("ctrl-u3", "att-u3", "y12", 2,
                                     prerequisites=["b" * 64], previous_cut="a" * 64)
    expect_refused(lambda: unobserved_obs.append_open(missing_digest),
                   "epoch 2 prerequisite absent", "not earlier")

    completed_ledger = ws / "completed-predecessor"
    completed_obs = F.ObserverLedger(completed_ledger)
    completed_meta = F.make_metadata("ctrl-cp", "att-cp", "y12", 1)
    completed_dir = ws / "completed-pred"
    F.write_local_attempt(completed_dir, completed_meta)
    completed_obs.append_open(completed_meta)
    completed_obs.append_close(completed_meta, completed_dir)
    close_digest = A.sha256_bytes(
        completed_ledger.read_bytes().splitlines(keepends=True)[-1])
    m2_done = F.make_metadata("ctrl-cp2", "att-cp2", "y12", 2,
                              prerequisites=[close_digest],
                              previous_cut=A.digest_dir(completed_dir).hex())
    expect_refused(lambda: completed_obs.append_open(m2_done),
                   "completed predecessor as prerequisite", "not an observed")


def test_repeated_requests():
    ws = workspace("repeated")
    metadata = F.make_metadata("ctrl-rep", "att-rep", "y12", 1)
    directory = ws / "attempt"
    F.write_local_attempt(directory, metadata)
    ledger = ws / "ledger"
    observer = F.ObserverLedger(ledger)
    observer.append_open(metadata)
    observer.append_close(metadata, directory)
    before = ledger.read_bytes()
    expect_refused(lambda: observer.append_open(metadata),
                   "duplicate open", "reused")
    expect_refused(lambda: observer.append_close(metadata, directory),
                   "duplicate close", "terminal")
    check(ledger.read_bytes() == before, "duplicate requests mutated ledger")
    first = A.evaluate_attempt(directory, ledger)
    second = A.evaluate_attempt(directory, ledger)
    third = A.evaluate_attempt(directory, ledger)
    count_case()
    check(first["eligible"] and first == second == third,
          "repeated evaluation is not stable")
    expect_refused(lambda: observer.append_open(
        F.make_metadata("ctrl-rep", "att-new", "y12", 1)),
        "reused controller identity", "controller identity")
    expect_refused(lambda: observer.append_open(
        F.make_metadata("ctrl-new", "att-rep", "y12", 1)),
        "reused attempt identity", "attempt identity")
    check(ledger.read_bytes() == before, "identity reuse mutated ledger")

    int_meta = F.make_metadata("ctrl-ri", "att-ri", "y12", 1)
    int_dir = ws / "interrupted"
    F.write_local_attempt(int_dir, int_meta, stop_after="sealed", interrupted=True)
    int_ledger = ws / "int-ledger"
    int_obs = F.ObserverLedger(int_ledger)
    int_obs.append_open(int_meta)
    int_obs.append_interrupt(int_meta, int_dir, stage="sealed")
    int_before = int_ledger.read_bytes()
    expect_refused(lambda: int_obs.append_interrupt(int_meta, int_dir, stage="sealed"),
                   "duplicate interrupt", "terminal")
    complete_dir = ws / "same-metadata-complete"
    F.write_local_attempt(complete_dir, int_meta)
    expect_refused(lambda: int_obs.append_close(int_meta, complete_dir),
                   "close after interrupt", "terminal")
    check(int_ledger.read_bytes() == int_before,
          "interrupt duplicate mutated ledger")
    expect_ineligible(A.evaluate_attempt(complete_dir, int_ledger),
                      "close attempt after interrupt", "not a close")


def test_foreign_attempts():
    ws = workspace("foreign")
    good_meta = F.make_metadata("ctrl-fo", "att-fo", "y12", 1)
    good_dir = ws / "good"
    F.write_local_attempt(good_dir, good_meta)
    ledger = ws / "ledger"
    observer = F.ObserverLedger(ledger)
    observer.append_open(good_meta)
    observer.append_close(good_meta, good_dir)
    before = ledger.read_bytes()

    wrong_pins = dict(A.ORIGINAL_PINS)
    wrong_pins["manifest"] = "f" * 64
    expect_refused(lambda: observer.append_open(
        F.make_metadata("ctrl-wp", "att-wp", "y12", 1, pins=wrong_pins)),
        "foreign pins", "pins")
    expect_refused(lambda: observer.append_open(
        F.make_metadata("ctrl-wa", "att-wa", "zzz", 1)),
        "foreign arm", "arm")
    expect_refused(lambda: observer.append_open(
        F.make_metadata("ctrl-we", "att-we", "y12", 0)),
        "zero epoch", "epoch")
    expect_refused(lambda: observer.append_open(
        F.make_metadata("ctrl-wn", "att-wn", "y12", 2, prerequisites=[],
                        previous_cut="a" * 64)),
        "epoch 2 without prerequisite", "prerequisite")
    check(ledger.read_bytes() == before, "foreign open mutated ledger")

    pred_meta = F.make_metadata("ctrl-fp", "att-fp", "y12", 1)
    pred_dir = ws / "pred"
    F.write_local_attempt(pred_dir, pred_meta, stop_after="sealed", interrupted=True)
    pred_ledger = ws / "pred-ledger"
    pred_obs = F.ObserverLedger(pred_ledger)
    pred_obs.append_open(pred_meta)
    pred_digest = pred_obs.append_interrupt(pred_meta, pred_dir, stage="sealed")
    pred_before = pred_ledger.read_bytes()
    expect_refused(lambda: pred_obs.append_open(
        F.make_metadata("ctrl-fw", "att-fw", "y12", 2,
                        prerequisites=[pred_digest], previous_cut="b" * 64)),
        "epoch 2 wrong previous cut", "previous cut")
    check(pred_ledger.read_bytes() == pred_before,
          "wrong previous cut mutated ledger")

    foreign_ledger = ws / "foreign-observer"
    foreign_obs = F.ObserverLedger(foreign_ledger, observer_id="foreign-observer")
    foreign_obs.append_open(good_meta)
    foreign_obs.append_close(good_meta, good_dir)
    expect_ineligible(A.evaluate_attempt(good_dir, foreign_ledger),
                      "foreign observer ledger", "foreign observer identity")

    expect_ineligible(A.evaluate_attempt(good_dir, ledger, expect_arm="c13"),
                      "expected arm mismatch", "arm")
    expect_ineligible(A.evaluate_attempt(good_dir, ledger, expect_epoch=2),
                      "expected epoch mismatch", "epoch")
    expect_ineligible(A.evaluate_attempt(good_dir, ledger,
                                         expect_controller_id="ctrl-other"),
                      "expected controller mismatch", "controller")
    expect_ineligible(A.evaluate_attempt(good_dir, ledger,
                                         expect_attempt_id="att-other"),
                      "expected attempt mismatch", "attempt")

    evidence_bytes = (good_dir / "evidence.json").read_bytes()
    journal_bytes = (good_dir / "attempt.jsonl").read_bytes()
    mutated = A.strict_loads(evidence_bytes)
    mutated["controller_id"] = "ctrl-mut"
    mutated_dir = write_local_bytes(ws / "mutated-evidence",
                                    A.canonical_json(mutated) + b"\n", journal_bytes)
    expect_ineligible(A.evaluate_attempt(mutated_dir, ledger),
                      "mutated local controller identity", "open record")
    mutated = A.strict_loads(evidence_bytes)
    mutated["pins"] = wrong_pins
    mutated_dir = write_local_bytes(ws / "mutated-pins",
                                    A.canonical_json(mutated) + b"\n", journal_bytes)
    expect_ineligible(A.evaluate_attempt(mutated_dir, ledger),
                      "mutated local pins", "local")


def test_replayed_predecessor():
    ws = workspace("replayed-predecessor")
    pred_meta = F.make_metadata("ctrl-rp1", "att-rp1", "y12", 1)
    pred_dir = ws / "pred"
    F.write_local_attempt(pred_dir, pred_meta, stop_after="sealed", interrupted=True)
    ledger = ws / "ledger"
    observer = F.ObserverLedger(ledger)
    observer.append_open(pred_meta)
    pred_digest = observer.append_interrupt(pred_meta, pred_dir, stage="sealed")
    pred_cut = A.digest_dir(pred_dir).hex()

    first_meta = F.make_metadata("ctrl-rp2", "att-rp2", "y12", 2,
                                 prerequisites=[pred_digest], previous_cut=pred_cut)
    first_dir = ws / "first-successor"
    F.write_local_attempt(first_dir, first_meta)
    observer.append_open(first_meta)
    observer.append_close(first_meta, first_dir)
    before = ledger.read_bytes()
    second_meta = F.make_metadata("ctrl-rp3", "att-rp3", "y12", 2,
                                  prerequisites=[pred_digest], previous_cut=pred_cut)
    expect_refused(lambda: observer.append_open(second_meta),
                   "replayed predecessor for second epoch 2", "consumed prerequisite")
    check(ledger.read_bytes() == before, "replayed predecessor mutated ledger")
    count_case()
    check(A.evaluate_attempt(first_dir, ledger, expect_epoch=2)["eligible"],
          "valid first successor should stay eligible")

    epoch_meta = F.make_metadata("ctrl-ep1", "att-ep1", "y12", 1)
    epoch_dir = ws / "epoch1-pred"
    F.write_local_attempt(epoch_dir, epoch_meta, stop_after="sealed", interrupted=True)
    epoch_ledger = ws / "epoch-ledger"
    epoch_obs = F.ObserverLedger(epoch_ledger)
    epoch_obs.append_open(epoch_meta)
    epoch_digest = epoch_obs.append_interrupt(epoch_meta, epoch_dir, stage="sealed")
    epoch_cut = A.digest_dir(epoch_dir).hex()
    expect_refused(lambda: epoch_obs.append_open(
        F.make_metadata("ctrl-ep3", "att-ep3", "y12", 3,
                        prerequisites=[epoch_digest], previous_cut=epoch_cut)),
        "epoch 1 predecessor reused for epoch 3", "prerequisite epoch")

    mutated_evidence = A.strict_loads((first_dir / "evidence.json").read_bytes())
    mutated_evidence["previous_cut"] = "c" * 64
    mutated_dir = write_local_bytes(ws / "mutated-cut",
                                    A.canonical_json(mutated_evidence) + b"\n",
                                    (first_dir / "attempt.jsonl").read_bytes())
    expect_ineligible(A.evaluate_attempt(mutated_dir, ledger),
                      "replayed predecessor with changed cut", "local")


def test_spliced_arm():
    ws = workspace("spliced")
    meta_a = F.make_metadata("ctrl-sa", "att-sa", "y12", 1)
    dir_a = ws / "arm-a"
    F.write_local_attempt(dir_a, meta_a)
    ledger_a = ws / "ledger-a"
    obs_a = F.ObserverLedger(ledger_a)
    obs_a.append_open(meta_a)
    obs_a.append_close(meta_a, dir_a)

    meta_b = F.make_metadata("ctrl-sb", "att-sb", "c13", 1)
    dir_b = ws / "arm-b"
    F.write_local_attempt(dir_b, meta_b)
    ledger_b = ws / "ledger-b"
    obs_b = F.ObserverLedger(ledger_b)
    obs_b.append_open(meta_b)
    obs_b.append_close(meta_b, dir_b)

    lines_a = (dir_a / "attempt.jsonl").read_bytes().splitlines(keepends=True)
    lines_b = (dir_b / "attempt.jsonl").read_bytes().splitlines(keepends=True)
    spliced_dir = write_local_bytes(ws / "spliced-local",
                                    (dir_a / "evidence.json").read_bytes(),
                                    b"".join(lines_a[:12] + lines_b[12:]))
    expect_ineligible(A.evaluate_attempt(spliced_dir, ledger_a),
                      "spliced local journal", "local")
    spliced_ledger = ws / "spliced-local-ledger"
    spliced_obs = F.ObserverLedger(spliced_ledger)
    spliced_obs.append_open(meta_a)
    spliced_before = spliced_ledger.read_bytes()
    expect_refused(lambda: spliced_obs.append_close(meta_a, spliced_dir),
                   "close spliced local journal", "local")
    check(spliced_ledger.read_bytes() == spliced_before,
          "refused spliced close mutated ledger")

    expect_ineligible(A.evaluate_attempt(dir_b, ledger_a),
                      "cross-arm local and ledger", "ledger")

    open_a = A.strict_loads(ledger_a.read_bytes().splitlines(keepends=True)[0])
    close_b = A.strict_loads(ledger_b.read_bytes().splitlines(keepends=True)[1])
    forged_close = dict(close_b)
    for field in ("controller_id", "attempt_id", "arm", "epoch", "pins",
                  "prerequisites", "previous_cut"):
        forged_close[field] = open_a[field]
    forged_ledger = ws / "forged-close-ledger"
    forged_ledger.write_bytes(rechain([open_a, forged_close]))
    expect_ineligible(A.evaluate_attempt(dir_a, forged_ledger),
                      "chain-valid close with foreign artifact digest",
                      "artifact digest")

    ledger_a_lines = ledger_a.read_bytes().splitlines(keepends=True)
    ledger_b_lines = ledger_b.read_bytes().splitlines(keepends=True)
    tampered_cases = {
        "reordered": b"".join([ledger_a_lines[1], ledger_a_lines[0]]),
        "dropped-open": ledger_a_lines[1],
        "duplicated": b"".join([ledger_a_lines[0], ledger_a_lines[0],
                                ledger_a_lines[1]]),
        "cross-spliced": b"".join([ledger_a_lines[0], ledger_b_lines[1]]),
        "duplicate-key": b'{"seq":0,"seq":0}\n',
    }
    for name, raw in tampered_cases.items():
        path = ws / ("tampered-" + name)
        path.write_bytes(raw)
        expect_ineligible(A.evaluate_attempt(dir_a, path),
                          "tampered ledger %s" % name, "ledger")


def test_source_audit():
    forbidden = {"socket", "subprocess", "http", "urllib", "requests", "asyncio",
                 "multiprocessing", "ctypes", "pty", "paramiko", "ftplib",
                 "telnetlib", "smtplib", "ssl", "xmlrpc"}
    for name in ("d239_adapter.py", "d239_observer_fixture.py"):
        tree = ast.parse((HERE / name).read_text(encoding="utf-8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        check(not (imports & forbidden),
              "%s imports forbidden modules %s" % (name, sorted(imports & forbidden)))
    count_case()


def main():
    start = time.perf_counter()
    ok = False
    try:
        test_valid_observations()
        print("GROUP valid ok")
        test_local_append_boundaries()
        print("GROUP local_append_boundaries ok")
        test_observer_append_boundaries()
        print("GROUP observer_append_boundaries ok")
        test_restore()
        print("GROUP restore ok")
        test_repeated_requests()
        print("GROUP repeated_requests ok")
        test_foreign_attempts()
        print("GROUP foreign_attempts ok")
        test_replayed_predecessor()
        print("GROUP replayed_predecessor ok")
        test_spliced_arm()
        print("GROUP spliced_arm ok")
        test_source_audit()
        print("GROUP source_audit ok")
        ok = True
    finally:
        elapsed = time.perf_counter() - start
        peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print("SUMMARY cases=%d checks=%d elapsed_s=%.4f peak_kib=%d"
              % (CASES, CHECKS, elapsed, peak_kib))
        if ok:
            shutil.rmtree(TMP_ROOT, ignore_errors=True)
        else:
            print("FAILED kept tree %s" % TMP_ROOT)


if __name__ == "__main__":
    main()

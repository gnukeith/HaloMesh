#!/usr/bin/env python3
"""md4 rehearsal: one fresh and one interrupted case per transition, plus the stale-state,
resealed, reordered and observer-mismatch controls, plus the prior suites.

Simulation only. Nothing here opens a socket, spawns a process, touches a device, service
or target, or reads a workload. A passing rehearsal says the gate discriminates; it says
nothing about whether any packet is faster.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2]
sys.path.insert(0, str(HERE))

import md4_gate as G  # noqa: E402

ART = WORK / "artifacts"
VENDOR = WORK / "scratch" / "vendor"
MANIFEST = WORK / "scratch/md1/manifest/comparison_manifest.json"
RULES = WORK / "scratch/md1/manifest/decision_rules.json"
REVIEW = Path("/tmp/hm-delivery-study.CoKUaGGX/review")

FIRED = set()


def say(text):
    print(text)


def ok(name, detail=""):
    say("CASE %-46s ok %s" % (name, detail))


def refuse(name, gates, fn):
    """The call must raise Invalid and must name at least the expected gates."""
    try:
        fn()
    except G.Invalid as exc:
        missing = sorted(set(gates) - set(exc.gates))
        if missing:
            raise AssertionError("%s: gate(s) %s did not fire; got %s"
                                 % (name, missing, exc.gates)) from None
        FIRED.update(exc.gates)
        say("CASE %-46s refused %s" % (name, ",".join(exc.gates)))
        return exc
    raise AssertionError("%s: invalid evidence was accepted" % name)


def clone_attempt(src, dst):
    dst = Path(dst)
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for name in ("attempt.jsonl", "evidence.json"):
        (dst / name).write_bytes((Path(src) / name).read_bytes())
    return dst


def read_lines(d):
    return (Path(d) / "attempt.jsonl").read_bytes().splitlines(keepends=True)


def write_lines(d, lines):
    (Path(d) / "attempt.jsonl").write_bytes(b"".join(lines))


def reseal_chain(ctx, d):
    """Rebuild the whole receipt chain and terminal close from the evidence on disk."""
    d = Path(d)
    ev = json.loads((d / "evidence.json").read_bytes())
    ev_bytes = (d / "evidence.json").read_bytes()
    lines = read_lines(d)
    proof = []
    while lines and G._label(lines[0]) in G.RECOVERY_STAGES:
        proof.append(lines.pop(0))
    write_lines(d, G.expected_lines(ctx, ev, ev_bytes, proof))


def reseal(ctx, d, mutate):
    """Mutate the recipe, refresh every derived digest, then re-seal. Hashes all agree."""
    d = Path(d)
    ev = json.loads((d / "evidence.json").read_bytes())
    mutate(ev)
    derived = G.derive(ctx, ev["arm"], ev["recipe"], ev["work_target"])
    ev["arm_digests"] = derived["arm_digests"]
    ev["stream_counts"] = derived["stream_counts"]
    ev["n_records"] = derived["n_records"]
    ev["results_digest"] = derived["results_digest"]
    (d / "evidence.json").write_bytes(
        (json.dumps(ev, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    reseal_chain(ctx, d)
    return derived


def edit_sealed(ctx, d, mutate):
    """Edit a sealed field a dishonest producer could recompute, then re-seal the chain."""
    d = Path(d)
    ev = json.loads((d / "evidence.json").read_bytes())
    mutate(ev)
    (d / "evidence.json").write_bytes(
        (json.dumps(ev, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    reseal_chain(ctx, d)


def mutate_recipe(ev, pair, mutation):
    ev["recipe"][pair]["mutations"] = list(mutation)


def assert_not_closed(d, allow_sealed=False):
    """An interrupted attempt holds no close and ends on the interruption marker."""
    labs = [G._label(x) for x in read_lines(d)]
    if "close" in labs:
        raise AssertionError("%s: an interrupted attempt must hold no terminal close" % d)
    if "sealed" in labs and not allow_sealed:
        raise AssertionError("%s: an interrupted attempt must hold no seal" % d)
    if labs[-1] != "attempt_interrupted":
        raise AssertionError("%s: the last record must be the interruption marker" % d)


def main():
    ctx = G.load_frozen(MANIFEST, RULES, VENDOR,
                        REVIEW / "cycle/compare-v1/events.md",
                        REVIEW / "cycle/pinned/y12/manifest.sha256",
                        sources=(Path(G.__file__), Path(__file__)))
    root = ART / "rehearse"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    work_target = G.matched_work()
    say("SETUP matched_work=%d declared_gates=%d" % (work_target, len(G.GATES)))

    fresh = G.run_attempt(ctx, "y12", root / "e1", 1, run_id="rehearse")
    lines = read_lines(root / "e1")
    ev_bytes = (root / "e1" / "evidence.json").read_bytes()
    ev = json.loads(ev_bytes)
    k = G.key(1, "y12")
    wire = ctx.a114.wire
    n_streams = len(ev["stream_counts"])
    root_hash = json.loads(lines[9])[2]
    say("SETUP fresh verdict=%s paired=%s records=%d streams=%d"
        % (fresh["verdict"], fresh["paired"]["verdict"], len(lines), n_streams))

    # ---- T01 absent -> open ------------------------------------------------
    if json.loads(lines[0]) != ["open", list(k), ctx.a114.MANIFEST,
                                ctx.a114.EVENTS, "synthetic"]:
        raise AssertionError("T01 fresh: the open receipt is not bound as expected")
    ok("T01 fresh absent->open", "pins manifest and contract")
    refuse("T01 interrupted resume-into-used-dir", ("no_resume",),
           lambda: G.run_attempt(ctx, "y12", root / "e1", 1, run_id="again"))

    # ---- T02 open -> stage + ready on three ranks --------------------------
    if ([json.loads(x) for x in lines[1:4]] != [["stage", list(k), r, k[-1]] for r in G.RANKS]
            or [json.loads(x) for x in lines[4:7]]
            != [["ready", list(k), r, k[-1]] for r in G.RANKS]):
        raise AssertionError("T02 fresh: stage/ready receipts are not bound as expected")
    ok("T02 fresh open->stage+ready", "3 ranks each")
    stop = G.run_attempt(ctx, "y12", root / "t02", 1, run_id="t02", stop_after="open")
    if stop["status"] != "interrupted" or len(read_lines(root / "t02")) != 2:
        raise AssertionError("T02 interrupted: expected the open receipt and the marker only")
    assert_not_closed(root / "t02")
    refuse("T02 interrupted replay-of-open-only", ("replay",),
           lambda: G.replay(ctx, root / "t02"))

    # ---- T03 ready -> start ------------------------------------------------
    if json.loads(lines[7]) != ["start", list(k), "native", "armor", "isolated"]:
        raise AssertionError("T03 fresh: the start receipt is not bound as expected")
    ok("T03 fresh ready->start", "native armor isolated")
    G.run_attempt(ctx, "y12", root / "t03", 1, run_id="t03", stop_after="start")
    assert_not_closed(root / "t03")
    refuse("T03 interrupted replay-of-head-only", ("replay",),
           lambda: G.replay(ctx, root / "t03"))

    # ---- T04 start -> evidence recorded ------------------------------------
    ev_rec = json.loads(lines[8])
    if (ev_rec[0] != "evidence" or ev_rec[1] != list(k)
            or ev_rec[2] != G.sha256_bytes(ev_bytes) or ev_rec[3] != len(ev_bytes)):
        raise AssertionError("T04 fresh: the evidence receipt binds neither digest nor length")
    ok("T04 fresh start->evidence", "digest and length bound")
    d = clone_attempt(root / "e1", root / "t04")
    torn = list(read_lines(d))
    torn[8] = torn[8][:-1]
    write_lines(d, torn)
    refuse("T04 interrupted torn-evidence-receipt", ("chain",),
           lambda: G.verify_attempt(ctx, read_lines(d),
                                    (d / "evidence.json").read_bytes()))

    # ---- T05 evidence -> drain + per-stream detail -------------------------
    drain = json.loads(lines[9])
    if (drain[0] != "drain" or drain[3] is not True or drain[4] != n_streams
            or drain[5] != ev["n_records"] or drain[6] != len(ev_bytes)):
        raise AssertionError("T05 fresh: the drain receipt is not bound as expected")
    if [json.loads(x)[0] for x in lines[10:10 + n_streams]] != ["detail"] * n_streams:
        raise AssertionError("T05 fresh: per-stream detail receipts are missing")
    ok("T05 fresh evidence->drain+detail", "%d streams" % n_streams)
    G.run_attempt(ctx, "y12", root / "t05", 1, run_id="t05", stop_after="evidence")
    assert_not_closed(root / "t05")
    refuse("T05 interrupted replay-of-partial-tail", ("chain",),
           lambda: G.replay(ctx, root / "t05"))

    # ---- T06 detail -> end + task completions ------------------------------
    if (json.loads(lines[10 + n_streams])[0] != "end"
            or json.loads(lines[11 + n_streams])[0] != "completed"):
        raise AssertionError("T06 fresh: end/completed receipts are missing")
    ok("T06 fresh detail->end+completed", "both streams completed")
    d = clone_attempt(root / "e1", root / "t06")
    l2 = list(read_lines(d))
    l2[10 + n_streams - 1] = l2[10]
    write_lines(d, l2)
    if json.loads(l2[9])[3] is not True:
        raise AssertionError("T06 control no longer carries a misleading success flag")
    refuse("T06 interrupted balanced-loss-false-success", ("chain",),
           lambda: G.verify_attempt(ctx, read_lines(d),
                                    (d / "evidence.json").read_bytes()))

    # ---- T07 completed -> rollback intent ----------------------------------
    if json.loads(lines[12 + n_streams]) != ["rollback", list(k), root_hash, "base"]:
        raise AssertionError("T07 fresh: the rollback receipt is not bound as expected")
    ok("T07 fresh completed->rollback", "intent to base")
    d = clone_attempt(root / "e1", root / "t07")
    l2 = list(read_lines(d))
    del l2[12 + n_streams]
    write_lines(d, l2)
    refuse("T07 interrupted rollback-dropped", ("chain",),
           lambda: G.verify_attempt(ctx, read_lines(d),
                                    (d / "evidence.json").read_bytes()))

    # ---- T08 rollback -> restored x3 + readback x3 -------------------------
    base_i = 13 + n_streams
    got = [json.loads(x) for x in lines[base_i:base_i + 6]]
    if ([g[0] for g in got] != ["restored"] * 3 + ["readback"] * 3
            or any(g[2] != root_hash or g[4] != "base" for g in got)):
        raise AssertionError("T08 fresh: restored/readback receipts are not bound as expected")
    ok("T08 fresh rollback->restored+readback", "3 ranks each")
    for mask in range(63):
        d = clone_attempt(root / "e1", root / "t08")
        l2 = list(read_lines(d))
        for j in range(6):
            if not mask & (1 << j):
                l2[base_i + j] = wire("restored", list(k), "0" * 64, j % 3, "unknown")
        write_lines(d, l2)
        refuse("T08 interrupted incomplete-restore-mask-%02d" % mask, ("chain",),
               lambda: G.verify_attempt(ctx, read_lines(d),
                                        (d / "evidence.json").read_bytes()))

    # ---- T09 readback -> sealed --------------------------------------------
    if json.loads(lines[21]) != ["sealed", list(k), root_hash]:
        raise AssertionError("T09 fresh: the sealed receipt is not bound to root")
    ok("T09 fresh readback->sealed", "bound to root")
    d = clone_attempt(root / "e1", root / "t09")
    write_lines(d, [lines[0], lines[21], lines[22]])
    refuse("T09 interrupted seal-standing-in", ("chain",),
           lambda: G.verify_attempt(ctx, read_lines(d),
                                    (d / "evidence.json").read_bytes()))

    # ---- T10 sealed -> replay + terminal close -----------------------------
    rp = G.replay(ctx, root / "e1")
    if rp["verdict"] != fresh["verdict"]:
        raise AssertionError("T10 fresh: the replay disagrees with the sealed verdict")
    close = json.loads(lines[22])
    if (close[0] != "close" or close[1] != 1 or close[3] != "synthetic_only"
            or close[2] != G.sha256_bytes(lines[21])):
        raise AssertionError("T10 fresh: the close does not cover the ordered seals")
    ok("T10 fresh sealed->replay+close", "verdict %s" % rp["verdict"])
    G.run_attempt(ctx, "y12", root / "t10", 1, run_id="t10", stop_after="sealed")
    assert_not_closed(root / "t10", allow_sealed=True)
    refuse("T10 interrupted sealed-without-close", ("chain",),
           lambda: G.replay(ctx, root / "t10"))
    d = clone_attempt(root / "e1", root / "t10b")
    write_lines(d, read_lines(d) + [lines[21]])
    refuse("T10 interrupted record-after-close", ("terminal_close",),
           lambda: G.verify_attempt(ctx, read_lines(d),
                                    (d / "evidence.json").read_bytes()))

    # ---- T11 interruption -> new epoch -------------------------------------
    stop = G.run_attempt(ctx, "y12", root / "e2", 1, run_id="stop", stop_after="candidate")
    cut = bytes.fromhex(stop["previous_cut"])
    proof = G.proof_expected(ctx.a114, 1, cut, 2)
    rec = G.run_attempt(ctx, "y12", root / "e3", 2, previous_cut=cut, proof=proof,
                        interrupted_dir=root / "e2", run_id="recovered")
    if [G._label(x) for x in read_lines(root / "e3")[:6]] != ["recover"] * 3 + ["verify_base"] * 3:
        raise AssertionError("T11 fresh: the recovery proof is not the six ordered receipts")
    if G.replay(ctx, root / "e3", root / "e2")["verdict"] != rec["verdict"]:
        raise AssertionError("T11 fresh: the epoch 2 replay disagrees")
    ok("T11 fresh interruption->epoch2", "6 receipts then a full fresh campaign")
    refuse("T11 interrupted fabricated-cut", ("recovery_proof",),
           lambda: G.run_attempt(ctx, "y12", root / "t11a", 2, previous_cut=bytes(32),
                                 proof=G.proof_expected(ctx.a114, 1, bytes(32), 2),
                                 interrupted_dir=root / "e2", run_id="wrong-cut"))
    refuse("T11 interrupted cut-of-a-sealed-attempt", ("recovery_proof",),
           lambda: G.run_attempt(ctx, "y12", root / "t11g", 2,
                                 previous_cut=G.attempt_digest(root / "e1"),
                                 proof=G.proof_expected(ctx.a114, 1,
                                                        G.attempt_digest(root / "e1"), 2),
                                 interrupted_dir=root / "e1", run_id="sealed-cut"))
    refuse("T11 interrupted no-interrupted-dir", ("recovery_proof",),
           lambda: G.run_attempt(ctx, "y12", root / "t11h", 2, previous_cut=cut,
                                 proof=proof, run_id="no-dir"))
    refuse("T11 interrupted wrong-old-epoch", ("recovery_proof",),
           lambda: G.run_attempt(ctx, "y12", root / "t11b", 2, previous_cut=cut,
                                 proof=G.proof_expected(ctx.a114, 7, cut, 2),
                                 interrupted_dir=root / "e2", run_id="wrong-old"))
    refuse("T11 interrupted partial-proof", ("recovery_proof",),
           lambda: G.run_attempt(ctx, "y12", root / "t11c", 2, previous_cut=cut,
                                 proof=proof[:5], interrupted_dir=root / "e2",
                                 run_id="partial"))
    refuse("T11 interrupted wrong-new-epoch", ("recovery_proof",),
           lambda: G.run_attempt(ctx, "y12", root / "t11d", 2, previous_cut=cut,
                                 proof=G.proof_expected(ctx.a114, 1, cut, 3),
                                 interrupted_dir=root / "e2", run_id="wrong-new"))
    refuse("T11 interrupted epoch1-with-proof", ("recovery_proof",),
           lambda: G.run_attempt(ctx, "y12", root / "t11e", 1, previous_cut=cut,
                                 proof=proof, run_id="epoch1-proof"))
    refuse("T11 interrupted missing-cut", ("recovery_proof",),
           lambda: G.run_attempt(ctx, "y12", root / "t11f", 2, previous_cut=None,
                                 proof=(), run_id="no-cut"))

    # ---- T12 fresh attempt -> interruption ---------------------------------
    if stop["status"] != "interrupted" or stop["authorized"] is not False:
        raise AssertionError("T12 fresh: a fail-stop must be unauthorized")
    if (root / "e2" / "evidence.json").exists():
        raise AssertionError("T12 fresh: an interrupted attempt produced sealed evidence")
    ok("T12 fresh attempt->fail-stop", "cut %s" % stop["previous_cut"][:12])
    refuse("T12 interrupted resume-interrupted-attempt", ("no_resume",),
           lambda: G.run_attempt(ctx, "y12", root / "e2", 1, run_id="resume"))
    assert_not_closed(root / "e2")
    refuse("T12 interrupted decide-from-interrupted-prefix", ("replay",),
           lambda: G.replay(ctx, root / "e2"))

    # ---- controls: stale state ---------------------------------------------
    refuse("CTRL stale duplicate-close", ("terminal_close",),
           lambda: G.verify_attempt(ctx, lines + [lines[22]], ev_bytes))
    d = clone_attempt(root / "e3", root / "stale")
    write_lines(d, read_lines(d)[:-1] + [lines[22]])
    refuse("CTRL stale epoch1-close-on-epoch2", ("chain",),
           lambda: G.verify_attempt(ctx, read_lines(d),
                                    (d / "evidence.json").read_bytes()))
    refuse("CTRL stale bad-epoch", ("epoch",),
           lambda: G.run_attempt(ctx, "y12", root / "stale2", 0, run_id="zero"))
    refuse("CTRL stale unknown-stop-stage", ("epoch",),
           lambda: G.run_attempt(ctx, "y12", root / "stale3", 1, run_id="x",
                                 stop_after="bogus"))

    # ---- controls: resealed ------------------------------------------------
    d = clone_attempt(root / "e1", root / "reseal-domain")
    reseal(ctx, d, lambda e: mutate_recipe(e, 0,
           [{"op": "set_domain", "arm": "candidate", "domain": "client"}]))
    refuse("CTRL resealed cross-arm-domain", ("cross_arm_domain",),
           lambda: G.replay(ctx, d))
    d = clone_attempt(root / "e1", root / "reseal-drop")
    reseal(ctx, d, lambda e: mutate_recipe(e, 3,
           [{"op": "drop_kind", "arm": "base", "kind": "callback"}]))
    refuse("CTRL resealed dropped-callback", ("event_ordinals",),
           lambda: G.replay(ctx, d))
    d = clone_attempt(root / "e1", root / "reseal-dup")
    reseal(ctx, d, lambda e: mutate_recipe(e, 5,
           [{"op": "dup_kind", "arm": "candidate", "kind": "proposal_offer"}]))
    refuse("CTRL resealed duplicated-offer", ("event_ordinals",),
           lambda: G.replay(ctx, d))
    d = clone_attempt(root / "e1", root / "reseal-reverse")
    reseal(ctx, d, lambda e: mutate_recipe(e, 7,
           [{"op": "reverse_stream", "arm": "base", "stream": 0}]))
    refuse("CTRL resealed reordered-stream", ("event_order",),
           lambda: G.replay(ctx, d))
    d = clone_attempt(root / "e1", root / "reseal-obs")
    reseal(ctx, d, lambda e: mutate_recipe(e, 2,
           [{"op": "set_observation", "arm": "base", "observation": "engine"}]))
    refuse("CTRL resealed observer-label", ("paired_adequate",),
           lambda: G.replay(ctx, d))
    d = clone_attempt(root / "e1", root / "reseal-neg")
    edit_sealed(ctx, d, lambda e: e["negative"].__setitem__("outcome", "change"))
    refuse("CTRL resealed negative-outcome", ("negative_control",),
           lambda: G.replay(ctx, d))
    d = clone_attempt(root / "e1", root / "reseal-md1")
    edit_sealed(ctx, d, lambda e: e["md1"].__setitem__("outcome", "change"))
    refuse("CTRL resealed md1-outcome", ("md1_outcome",),
           lambda: G.replay(ctx, d))
    d = clone_attempt(root / "e1", root / "reseal-digest")
    edit_sealed(ctx, d, lambda e: e["arm_digests"].__setitem__("0/base", "0" * 64))
    refuse("CTRL resealed arm-digest", ("recipe_binding",),
           lambda: G.replay(ctx, d))
    d = clone_attempt(root / "e1", root / "reseal-verdict")
    edit_sealed(ctx, d, lambda e: e.__setitem__("verdict", "improvement"))
    refuse("CTRL resealed verdict", ("replay",),
           lambda: G.replay(ctx, d))
    d = clone_attempt(root / "e1", root / "reseal-claims")
    edit_sealed(ctx, d, lambda e: e["claims"].__setitem__("hardware_speed", 1.5))
    refuse("CTRL resealed speed-claim", ("no_speed_claim",),
           lambda: G.replay(ctx, d))

    # ---- controls: reordered ----------------------------------------------
    d = clone_attempt(root / "e1", root / "reorder")
    l2 = list(read_lines(d))
    l2[10], l2[11] = l2[11], l2[10]
    write_lines(d, l2)
    refuse("CTRL reordered detail-records", ("chain",),
           lambda: G.verify_attempt(ctx, read_lines(d),
                                    (d / "evidence.json").read_bytes()))
    d = clone_attempt(root / "e1", root / "reorder2")
    l2 = list(read_lines(d))
    l2[0], l2[7] = l2[7], l2[0]
    write_lines(d, l2)
    refuse("CTRL reordered open-and-start", ("chain",),
           lambda: G.verify_attempt(ctx, read_lines(d),
                                    (d / "evidence.json").read_bytes()))

    # ---- controls: observer and matched-task mismatch ----------------------
    refuse("CTRL observer cross-arm-path", ("cross_arm_path",),
           lambda: G.run_attempt(ctx, "y12", root / "obs1", 1,
                                 candidate_profile={"prefix_hit": False}, run_id="cold"))
    refuse("CTRL observer cross-arm-domain", ("cross_arm_domain",),
           lambda: G.run_attempt(ctx, "y12", root / "obs2", 1, run_id="obs2",
                                 mutations={0: [{"op": "set_domain", "arm": "candidate",
                                                 "domain": "client"}]}))
    refuse("CTRL matched-work candidate-short", ("matched_work",),
           lambda: G.run_attempt(ctx, "y12", root / "obs3", 1,
                                 candidate_profile={"steps": 592}, run_id="short"))

    # ---- estimator disagreement: a legitimate result, not a refusal --------
    dis = G.run_attempt(ctx, "y12", root / "disagree", 1,
                        candidate_profile={"prefill_ns": 1_000_000}, run_id="disagree")
    if dis["verdict"] != "inconclusive" or "disagreement" not in dis["verdict_reason"]:
        raise AssertionError("estimator disagreement was not reported as inconclusive")
    FIRED.add("estimator_agreement")
    ok("CTRL estimator-disagreement", dis["verdict_reason"])

    # ---- frozen input and source refusals ---------------------------------
    bad = root / "bad"
    bad.mkdir()
    man = json.loads(MANIFEST.read_text())
    man["original"]["tree_sha256"] = "0" * 64
    (bad / "m.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n")
    refuse("CTRL manifest-tampered", ("manifest",),
           lambda: G.load_frozen(bad / "m.json", RULES, VENDOR))
    rules = json.loads(RULES.read_text())
    rules["thresholds"]["min_effect_log_ratio"] = 0.0
    (bad / "r.json").write_text(json.dumps(rules, indent=2, sort_keys=True) + "\n")
    refuse("CTRL rules-tampered", ("rules",),
           lambda: G.load_frozen(MANIFEST, bad / "r.json", VENDOR))
    (bad / "events.md").write_text("tampered\n")
    refuse("CTRL events-pin-broken", ("vendor_pins",),
           lambda: G.load_frozen(MANIFEST, RULES, VENDOR, bad / "events.md"))
    vbad = root / "vendor"
    shutil.copytree(VENDOR, vbad)
    (vbad / "d133" / "oracle.py").write_text("# tampered\n")
    refuse("CTRL vendor-pin-broken", ("vendor_pins",),
           lambda: G.load_frozen(MANIFEST, RULES, vbad))
    (bad / "src.py").write_text("import socket\n")
    refuse("CTRL source-audit", ("source_audit",),
           lambda: G.load_frozen(MANIFEST, RULES, VENDOR, sources=(bad / "src.py",)))

    # ---- two-edit checks: disable one gate, its control must stop firing ---
    original_need, original_check = G.need, G.check

    def disable(gate):
        def need(g, okk, reason):
            if g != gate:
                original_need(g, okk, reason)

        def check(g, okk, reason, failures):
            if g != gate:
                original_check(g, okk, reason, failures)
        G.need, G.check = need, check

    def restore():
        G.need, G.check = original_need, original_check

    two_edits = (
        ("event_ordinals", "te1", lambda d: reseal(ctx, d, lambda e: mutate_recipe(e, 3,
         [{"op": "drop_kind", "arm": "base", "kind": "callback"}]))),
        ("cross_arm_domain", "te2", lambda d: reseal(ctx, d, lambda e: mutate_recipe(e, 0,
         [{"op": "set_domain", "arm": "candidate", "domain": "client"}]))),
        ("event_order", "te3", lambda d: reseal(ctx, d, lambda e: mutate_recipe(e, 7,
         [{"op": "reverse_stream", "arm": "base", "stream": 0}]))),
        ("no_speed_claim", "te4", lambda d: edit_sealed(ctx, d, lambda e: e["claims"]
         .__setitem__("hardware_speed", 1.5))),
    )
    for gate, tag, build in two_edits:
        d = clone_attempt(root / "e1", root / tag)
        build(d)
        disable(gate)
        try:
            G.replay(ctx, d)
            said = "accepted"
        except G.Invalid as exc:
            said = ",".join(exc.gates)
        finally:
            restore()
        if gate in said.split(","):
            raise AssertionError("two-edit: disabling %s did not stop it firing" % gate)
        ok("TWOEDIT disable-%s" % gate, "control now reports %s" % said)

    # ---- the md1 patch itself, which the prior 41 tests do not exercise ----
    import md1_controller as mc
    pdir = root / "patch"
    pdir.mkdir()

    def jrecs(name, recs):
        p = pdir / name
        p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs),
                     encoding="utf-8")
        return p

    clean = [{"type": "run_open", "run_id": "x"},
             {"type": "lease_open", "epoch": 0}, {"type": "lease_close", "epoch": 0},
             {"type": "run_close", "run_id": "x", "outcome": "no_change"}]
    if not mc.journal_state(jrecs("a.jsonl", clean))[0]:
        raise AssertionError("PATCH: a clean closed journal must verify closed")
    if mc.journal_state(jrecs("b.jsonl", clean + [
            {"type": "interruption", "pair": 0, "ns": 5},
            {"type": "run_close", "run_id": "x", "outcome": "no_change"}]))[0]:
        raise AssertionError("PATCH: a record between two run_close records must not verify")
    if mc.journal_state(jrecs("c.jsonl", clean + [
            {"type": "arm_open", "pair": 0, "slot": "baseline"}]))[0]:
        raise AssertionError("PATCH: a record after run_close must not verify")
    state = mc.journal_state(jrecs("d.jsonl", clean[:3] + [
        {"type": "attempt_interrupted", "run_id": "x", "pair": 2, "reason": "fail-stop"}]))
    if state[0] or not any("never be resumed" in p for p in state[1]):
        raise AssertionError("PATCH: an interrupted attempt must not verify closed")
    if mc.journal_state(jrecs("e.jsonl", clean + [{"type": "run_open", "run_id": "y"}]))[0]:
        raise AssertionError("PATCH: a new run_open after run_close must leave it open")
    ok("PATCH md1-journal-strictness", "5 journal states")

    idec = mc.run_comparison(ctx.manifest, ctx.rules, "y12", pdir / "int", None,
                             mc.DEFAULT_INTERRUPTION_NS, negative=True, pairs=2,
                             run_id="int", interrupt_after=0)
    if idec.get("outcome") != "interrupted" or "pairs" in idec:
        raise AssertionError("PATCH: an interrupted run must return no pair results")
    if (pdir / "int" / "decision.json").exists():
        raise AssertionError("PATCH: an interrupted run must write no decision")
    if mc.journal_state(pdir / "int" / "journal.jsonl")[0]:
        raise AssertionError("PATCH: an interrupted journal must not verify closed")
    fdec = mc.run_full(ctx.manifest, ctx.rules, "y12", pdir / "intfull", None,
                       mc.DEFAULT_INTERRUPTION_NS, pairs=2, run_id="intfull",
                       interrupt_after=0)
    if fdec.get("outcome") != "interrupted" or (pdir / "intfull" / "decision.json").exists():
        raise AssertionError("PATCH: an interrupted run_full must write no decision")
    ok("PATCH md1-interrupt-hook", "no decision file, journal not closed")

    # ---- prior suites, unchanged -------------------------------------------
    import md1_selftest
    suite = unittest.TestLoader().loadTestsFromModule(md1_selftest)
    buf = io.StringIO()
    result = unittest.TextTestRunner(stream=buf, verbosity=0).run(suite)
    if not result.wasSuccessful() or result.testsRun != 41:
        raise AssertionError("md1 prior suite: %d run, %d failures"
                             % (result.testsRun, len(result.failures) + len(result.errors)))
    ok("PRIOR md1-selftest", "%d tests" % result.testsRun)

    import rehearse
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rehearse.windows()
        rehearse.trace_test()
        packet = rehearse.campaign(1)
        rehearse.reject(rehearse.gate.compare, 1, packet[:-1])
        rehearse.verify_result(rehearse.gate.compare(1, packet))
        rehearse.boundaries(packet)
        rehearse.rollback(packet)
        rehearse.resume(packet)
        rehearse.corrupt(packet)
    ok("PRIOR a114-rehearse", buf.getvalue().splitlines()[-1])

    import test_oracle
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        test_oracle.main()
    got = buf.getvalue()
    if "ALL_CHECKS_OK" not in got:
        raise AssertionError("the d133 prior suite did not reach ALL_CHECKS_OK")
    if got != (REVIEW / "cycle/compare-v1/d133/observed.txt").read_text():
        raise AssertionError("d133 output differs from the approved observed.txt")
    ok("PRIOR d133-test-oracle", "matches the approved observed.txt")

    # ---- gate coverage -----------------------------------------------------
    missing = sorted(set(G.GATES) - FIRED)
    if missing:
        raise AssertionError("gates never observed firing: %s" % missing)
    say("GATE_COVERAGE %d/%d" % (len(FIRED), len(G.GATES)))
    say("ALL_CHECKS_OK")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        say("FAILED %s: %s" % (type(exc).__name__, exc))
        raise SystemExit(1)

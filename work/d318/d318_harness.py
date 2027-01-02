#!/usr/bin/env python3
"""D318 additive harness: one trial identity on both genuine MD7 scorer entries.

Reads pinned inputs read-only and writes only under work/d318/out. L2 synthetic CPU.
Exit 0 iff every required control and independent artifact check behaves as stated.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CYCLE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
Q = CYCLE / "compare-v1"
OUT = HERE / "out"
sys.path.insert(0, str(HERE))

import md7_compare as M  # noqa: E402

G, F, A = M.G, M.F, M.A
FAST = dict(M.FAST)
CHECKS = []
RESULTS = {}
T0 = time.perf_counter_ns()


def check(name, cond, detail=""):
    CHECKS.append({"name": name, "ok": bool(cond), "detail": str(detail)[:400]})
    if not cond:
        print("FAIL %-52s %s" % (name, detail))


def fresh(path):
    p = Path(path)
    shutil.rmtree(p, ignore_errors=True)
    p.mkdir(parents=True)
    return p


def trial_plan(run_group, arm, *, attempt_seq=1, last_seq=1, prior=(), strongest="c13",
               **extra):
    p = {"schema": "d318-trial-request/1", "run_group": run_group, "arm": arm,
         "strongest_arm": strongest, "attempt_seq": attempt_seq,
         "last_attempt_seq": last_seq, "prior": list(prior)}
    p.update(extra)
    return p


def run_invalid(name, **kw):
    root = OUT / "invalid" / name
    shutil.rmtree(root, ignore_errors=True)
    case = M.Case("invalid_" + name, "denied", "D318 invalid trial control")
    entry = M.run_eligible(
        ctx, case, root / "run", profile=FAST, cohort_scenario=cold, cohort_repeat=0,
        run_id=kw.pop("run_id", "d318-inv-" + name), **kw)
    detail = case.denials[0] if case.denials else {"gate": None, "detail": "accepted"}
    return case, entry, root, detail


def copy_tree(src, dst):
    dst = Path(dst)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    return dst


def main():
    global ctx, cold, warm
    OUT.mkdir(parents=True, exist_ok=True)
    fresh(OUT / "valid_y12")
    fresh(OUT / "valid_c13")
    fresh(OUT / "recovery")
    fresh(OUT / "invalid")
    fresh(OUT / "tamper")
    ctx = M.build_ctx()
    cold, warm = M.pick_scenarios()
    RESULTS["scenarios"] = {"cold": cold, "warm": warm}

    # ================= 1. valid y12 trial: both genuine entries =============
    y_root = OUT / "valid_y12"
    y_ledger = F.ObserverLedger(y_root / "ledger.jsonl")
    y_trial = trial_plan("d318-y12", "y12")
    y_case = M.Case("y12_valid_trial", "eligible", "valid repeated 10-pair AB/BA")
    t0 = time.perf_counter()
    y_entry = M.run_eligible(
        ctx, y_case, y_root / "run", profile=FAST, cohort_scenario=cold,
        cohort_repeat=0, ledger=y_ledger, run_id="d318-y12", trial=y_trial)
    y_elapsed = time.perf_counter() - t0
    y_state = getattr(y_case, "trial_state", {})
    check("valid_y12_eligible", y_case.eligible and y_entry is not None
          and not y_case.denials, y_case.denials)
    check("valid_y12_trial_state_ok",
          y_state.get("ok") is True and y_state.get("check", {}).get("ok") is True
          and len(y_state.get("trial_identity_digest", "")) == 64,
          y_state.get("first_mismatch"))
    check("valid_y12_entry_binds_identity",
          isinstance(y_entry, dict)
          and y_entry.get("trial_identity_digest") == y_state.get("trial_identity_digest")
          and y_entry.get("trial_identity", {}).get("core_digest")
          == y_state.get("core", {}).get("core_digest")
          and y_entry.get("trial_identity", {}).get("path_a_artifact_digest")
          == y_state.get("path_a", {}).get("artifact_digest")
          and y_entry.get("trial_identity", {}).get("path_b_artifact_digest")
          == y_state.get("path_b", {}).get("artifact_digest"),
          y_entry.get("trial_identity") if isinstance(y_entry, dict) else None)
    y_core = y_state.get("core", {})
    y_pa, y_pb = y_state.get("path_a", {}), y_state.get("path_b", {})
    wl = y_core.get("workload", {})
    check("valid_y12_genuine_path_a_artifacts",
          y_pa.get("entry") == "md1_controller.run_comparison"
          and y_pa.get("status") == "complete"
          and (y_root / "run" / "path_a" / "candidate" / "decision.json").is_file()
          and (y_root / "run" / "path_a" / "negative" / "decision.json").is_file()
          and y_pa.get("run_ids")
          == {"candidate": "d318-y12-A", "negative": "d318-y12-A-neg"},
          y_pa.get("run_ids"))
    check("valid_y12_genuine_path_b_artifacts",
          y_pb.get("entry") == "md4_gate.run_attempt+replay+d239"
          and y_pb.get("status") == "complete"
          and y_pb.get("observer", {}).get("eligible") is True
          and (y_root / "run" / "attempt" / "evidence.json").is_file()
          and (y_root / "run" / "receipt" / "evidence.json").is_file()
          and y_pb.get("observer", {}).get("close_digest"),
          y_pb.get("observer"))
    # valid repeated 10-pair comparison: 10 distinct pair repeats, AB/BA balanced
    order = [r["order"] for r in wl.get("pair_order", [])]
    own_rows = y_core.get("ownership", {}).get("rows", [])
    timing_rows = y_core.get("timing_axis", {}).get("pairs", [])
    check("valid_repeated_pair_accepted",
          wl.get("pairs") == 10 and wl.get("work_target") == 1350
          and wl.get("steps") == 600 and wl.get("streams") == 2
          and order == ["AB" if i % 2 == 0 else "BA" for i in range(10)]
          and wl.get("order_balance") == {"AB": 5, "BA": 5}
          and len(own_rows) == 20 and len(timing_rows) == 10
          and sum(len(r["history_ids"]) for r in own_rows) == 40
          and [r["pair"] for r in timing_rows] == list(range(10)),
          (order, wl.get("work_target"), len(own_rows), len(timing_rows)))
    check("valid_y12_repeated_evaluation_stable",
          M.check_trial_proofs(y_core, y_pa, y_pb) == y_state.get("check"),
          M.check_trial_proofs(y_core, y_pa, y_pb).get("first_mismatch"))
    RESULTS["valid_y12"] = {
        "eligible": bool(y_case.eligible), "wall_s": round(y_elapsed, 3),
        "trial_identity_digest": y_state.get("trial_identity_digest"),
        "core_digest": y_core.get("core_digest"),
        "workload_digest": y_core.get("workload_digest"),
        "ownership_digest": y_core.get("ownership_digest"),
        "timing_digest": y_core.get("timing_digest"),
        "attempt_sequence_digest": y_core.get("attempt_sequence_digest"),
        "rollback_digest": y_core.get("rollback_digest"),
        "path_a_artifact_digest": y_pa.get("artifact_digest"),
        "path_b_artifact_digest": y_pb.get("artifact_digest"),
        "pins": y_core.get("pins"),
        "attempt_sequence": y_core.get("attempt_sequence"),
        "rollback": y_core.get("rollback"),
    }

    # ================= 2. valid c13 trial: across-arm valid proof ===========
    c_root = OUT / "valid_c13"
    c_ledger = F.ObserverLedger(c_root / "ledger.jsonl")
    c_trial = trial_plan("d318-c13", "c13", strongest="y12")
    c_case = M.Case("c13_valid_trial", "eligible", "valid alternate arm proof")
    t0 = time.perf_counter()
    c_entry = M.run_eligible(
        ctx, c_case, c_root / "run", profile=FAST, cohort_scenario=cold,
        cohort_repeat=0, ledger=c_ledger, run_id="d318-c13", trial=c_trial)
    c_elapsed = time.perf_counter() - t0
    c_state = getattr(c_case, "trial_state", {})
    c_core = c_state.get("core", {})
    c_pa, c_pb = c_state.get("path_a", {}), c_state.get("path_b", {})
    check("valid_c13_eligible",
          c_case.eligible and c_entry is not None and c_state.get("ok") is True
          and not c_case.denials, c_case.denials)
    check("valid_c13_pin_triplet",
          c_state.get("ok") is True
          and c_core.get("pins", {}).get("reference") == y_core["pins"]["reference"]
          and c_core.get("pins", {}).get("strongest") == y_core["pins"]["candidate"]
          and c_core.get("pins", {}).get("candidate") == y_core["pins"]["strongest"]
          and c_core.get("pins", {}).get("strongest_arm") == "y12"
          and c_core.get("pins", {}).get("candidate_arm") == "c13",
          c_core.get("pins"))
    check("valid_c13_own_proofs_agree",
          M.check_trial_proofs(c_core, c_pa, c_pb).get("ok") is True,
          M.check_trial_proofs(c_core, c_pa, c_pb).get("first_mismatch"))
    RESULTS["valid_c13"] = {
        "eligible": bool(c_case.eligible), "wall_s": round(c_elapsed, 3),
        "trial_identity_digest": c_state.get("trial_identity_digest"),
        "core_digest": c_core.get("core_digest"),
        "pins": c_core.get("pins"),
    }

    # ================= 3. aborted restart: E2 interrupt + epoch-2 recovery ===
    r_root = OUT / "recovery"
    r_ledger = F.ObserverLedger(r_root / "ledger.jsonl")
    i_case = M.Case("recovery_E2_interrupt", "denied", "aborted epoch 1")
    t0 = time.perf_counter()
    e2 = M.run_interrupted(ctx, i_case, r_root / "e2", stage="candidate",
                           prefix_count=8, ledger=r_ledger, run_id="d318-rec")
    e2_elapsed = time.perf_counter() - t0
    check("aborted_restart_interruption_denied",
          e2 is not None and not i_case.eligible
          and i_case.first_missing()["gate"] == "interruption",
          i_case.denials)
    r_prior = [{"seq": 1, "attempt_dir": e2["attempt_dir"],
                "receipt_dir": str(r_root / "e2" / "receipt")}]
    r_trial = trial_plan("d318-rec", "y12", attempt_seq=2, last_seq=2, prior=r_prior)
    r_case = M.Case("recovery_E4_valid", "eligible", "epoch 2 recovery")
    t0 = time.perf_counter()
    r_entry = M.run_eligible(
        ctx, r_case, r_root / "e4", epoch=2, profile=FAST, cohort_scenario=warm,
        cohort_repeat=1, ledger=r_ledger, run_id="d318-rec",
        attempt_id="d318-rec-2", trial=r_trial)
    r_elapsed = time.perf_counter() - t0
    r_state = getattr(r_case, "trial_state", {})
    r_core = r_state.get("core", {})
    r_pa, r_pb = r_state.get("path_a", {}), r_state.get("path_b", {})
    check("aborted_restart_epoch2_eligible",
          r_case.eligible and r_entry is not None and r_state.get("ok") is True
          and not r_case.denials, r_case.denials)
    seq = r_core.get("attempt_sequence", [])
    check("aborted_restart_sequence_and_rollback",
          [x.get("status") for x in seq] == ["interrupted", "sealed"]
          and [x.get("epoch") for x in seq] == [1, 2]
          and r_core.get("rollback", {}).get("previous_cut_md4")
          == seq[0].get("attempt_digest")
          and r_core.get("rollback", {}).get("observer_prerequisite")
          == seq[0].get("observer_interrupt_digest")
          and r_core.get("rollback", {}).get("observer_previous_cut")
          == seq[0].get("observer_receipt_digest")
          and r_core.get("rollback", {}).get("recovery_lines_digest")
          and r_core.get("rollback", {}).get("rollback_chain_digest"),
          r_core.get("rollback"))
    check("valid_repeated_pair_across_epoch_restart",
          y_core.get("workload_digest") == r_core.get("workload_digest")
          and y_core.get("ownership_digest") == r_core.get("ownership_digest")
          and y_core.get("timing_digest") == r_core.get("timing_digest")
          and y_core.get("attempt_sequence_digest")
          != r_core.get("attempt_sequence_digest")
          and y_state.get("trial_identity_digest")
          != r_state.get("trial_identity_digest")
          and M.check_trial_proofs(r_core, r_pa, r_pb).get("ok") is True,
          (y_core.get("workload_digest"), r_core.get("workload_digest")))
    RESULTS["recovery"] = {
        "e2_wall_s": round(e2_elapsed, 3), "e4_wall_s": round(r_elapsed, 3),
        "eligible": bool(r_case.eligible),
        "trial_identity_digest": r_state.get("trial_identity_digest"),
        "core_digest": r_core.get("core_digest"),
        "workload_digest": r_core.get("workload_digest"),
        "ownership_digest": r_core.get("ownership_digest"),
        "timing_digest": r_core.get("timing_digest"),
        "rollback_digest": r_core.get("rollback_digest"),
        "attempt_sequence": seq,
        "rollback": r_core.get("rollback"),
    }

    # ================= 4. sequence and incomplete controls (zero scoring) ====
    y_pins = y_core.get("pins", {})
    e4_prior = {"seq": 2, "attempt_dir": str(r_root / "e4" / "attempt"),
                "receipt_dir": str(r_root / "e4" / "receipt")}
    inv_cases = []

    def inv(label, expect_field, expect_substr="", **kw):
        case, entry, root, detail = run_invalid(label, **kw)
        ok = (not case.eligible and entry is None and case.entry is None
              and case.score_s == 0.0 and detail.get("gate") == "trial_identity"
              and expect_field in str(detail.get("detail", ""))
              and expect_substr in str(detail.get("detail", ""))
              and not root.exists())
        check("invalid_" + label, ok,
              (detail, "score_s=%r" % case.score_s, "root_exists=%s" % root.exists()))
        return label, detail, case.score_s, root.exists()

    inv_cases.append(inv("missing_prior", "attempt_sequence",
                         ledger=r_ledger, run_id="d318-inv-missing-prior",
                         epoch=2,
                         trial=trial_plan("d318-inv-missing-prior", "y12",
                                          attempt_seq=2, last_seq=2, prior=[])))
    inv_cases.append(inv("aborted_same_epoch", "attempt_sequence",
                         ledger=r_ledger, run_id="d318-inv-same-epoch",
                         trial=trial_plan("d318-inv-same-epoch", "y12",
                                          attempt_seq=1, last_seq=1,
                                          prior=[r_prior[0]])))
    inv_cases.append(inv("wrong_recovery_cut", "rollback",
                         ledger=r_ledger, run_id="d318-inv-wrong-cut",
                         epoch=2, previous_cut=b"\x00" * 32,
                         trial=trial_plan("d318-inv-wrong-cut", "y12",
                                          attempt_seq=2, last_seq=2, prior=r_prior)))
    inv_cases.append(inv("duplicate_sequence", "attempt_sequence", "duplicate",
                         ledger=r_ledger, run_id="d318-inv-dup", epoch=3,
                         trial=trial_plan("d318-inv-dup", "y12",
                                          attempt_seq=3, last_seq=3,
                                          prior=[r_prior[0], r_prior[0]])))
    inv_cases.append(inv("missing_sequence", "attempt_sequence", "missing",
                         ledger=r_ledger, run_id="d318-inv-gap", epoch=3,
                         trial=trial_plan("d318-inv-gap", "y12",
                                          attempt_seq=3, last_seq=3,
                                          prior=[r_prior[0],
                                                 dict(e4_prior, seq=3)])))
    inv_cases.append(inv("late_last_attempt", "last_attempt_seq", "late",
                         ledger=r_ledger, run_id="d318-inv-late", epoch=2,
                         trial=trial_plan("d318-inv-late", "y12",
                                          attempt_seq=2, last_seq=1,
                                          prior=r_prior)))
    inv_cases.append(inv("late_after_sealed", "attempt_sequence", "terminal",
                         ledger=r_ledger, run_id="d318-inv-late-sealed", epoch=3,
                         trial=trial_plan("d318-inv-late-sealed", "y12",
                                          attempt_seq=3, last_seq=3,
                                          prior=[r_prior[0], e4_prior])))
    inv_cases.append(inv("missing_last_attempt", "last_attempt_seq", "missing",
                         ledger=r_ledger, run_id="d318-inv-missing-last",
                         trial=trial_plan("d318-inv-missing-last", "y12",
                                          attempt_seq=1, last_seq=2)))
    inv_cases.append(inv("incomplete_final", "incomplete", "",
                         ledger=F.ObserverLedger(OUT / "invalid" / "incomplete-ledger.jsonl"),
                         run_id="d318-inv-incomplete", request_close=False,
                         trial=trial_plan("d318-inv-incomplete", "y12")))
    inv_cases.append(inv("wrong_reference_plan", "pins.reference", "",
                         ledger=r_ledger, run_id="d318-inv-wrong-ref",
                         trial=trial_plan("d318-inv-wrong-ref", "y12",
                                          reference_pin=y_pins.get("strongest"))))
    RESULTS["invalid_trials"] = [
        {"name": n, "gate": d.get("gate"), "detail": d.get("detail"),
         "score_s": s, "root_created": rc}
        for n, d, s, rc in inv_cases
    ]

    # ================= 5. across-arm replacement / stale one-path receipts ==
    c_pa = copy.deepcopy(c_state["path_a"])
    c_pb = copy.deepcopy(c_state["path_b"])
    cross_a = M.check_trial_proofs(y_core, c_pa, y_pb)
    cross_b = M.check_trial_proofs(y_core, y_pa, c_pb)
    check("across_arm_replacement_path_a_refused",
          cross_a.get("ok") is False
          and cross_a.get("first_mismatch", [None])[0] in ("path_a.core_digest",
                                                           "path_a.pins"),
          cross_a.get("first_mismatch"))
    check("across_arm_replacement_path_b_refused",
          cross_b.get("ok") is False
          and cross_b.get("first_mismatch", [None])[0] in ("path_b.core_digest",
                                                           "path_b.pins"),
          cross_b.get("first_mismatch"))

    e4_pa = copy.deepcopy(r_state["path_a"])
    e4_pb = copy.deepcopy(r_state["path_b"])
    stale_a = M.check_trial_proofs(y_core, e4_pa, y_pb)
    stale_b = M.check_trial_proofs(y_core, y_pa, e4_pb)
    check("stale_receipt_only_path_a_refused",
          stale_a.get("ok") is False
          and stale_a.get("first_mismatch", [None])[0] == "path_a.core_digest",
          stale_a.get("first_mismatch"))
    check("stale_receipt_only_path_b_refused",
          stale_b.get("ok") is False
          and stale_b.get("first_mismatch", [None])[0] == "path_b.core_digest",
          stale_b.get("first_mismatch"))
    mut_a = copy.deepcopy(y_pa)
    mut_a["trial_identity_digest"] = "0" * 64
    mut_b = copy.deepcopy(y_pb)
    mut_b["trial_identity_digest"] = "0" * 64
    check("stale_digest_only_path_a_refused",
          M.check_trial_proofs(y_core, mut_a, y_pb).get("ok") is False
          and M.check_trial_proofs(y_core, mut_a, y_pb)
          .get("first_mismatch", [None])[0] == "path_a",
          M.check_trial_proofs(y_core, mut_a, y_pb).get("first_mismatch"))
    check("stale_digest_only_path_b_refused",
          M.check_trial_proofs(y_core, y_pa, mut_b).get("ok") is False
          and M.check_trial_proofs(y_core, y_pa, mut_b)
          .get("first_mismatch", [None])[0] == "path_b",
          M.check_trial_proofs(y_core, y_pa, mut_b).get("first_mismatch"))
    RESULTS["cross_arm_and_stale"] = {
        "cross_a": cross_a.get("first_mismatch"),
        "cross_b": cross_b.get("first_mismatch"),
        "stale_a": stale_a.get("first_mismatch"),
        "stale_b": stale_b.get("first_mismatch"),
    }

    # ================= 6. candidate vs wrong reference (real artifacts) =====
    # path A: tamper the actual sealed path-A candidate decision baseline pin
    ref_root = fresh(OUT / "tamper" / "path_a")
    copy_tree(y_root / "run" / "path_a", ref_root / "path_a")
    dec_path = ref_root / "path_a" / "candidate" / "decision.json"
    dec = json.loads(dec_path.read_bytes())
    dec["arm_identity"]["original_tree_sha256"] = y_pins["strongest"]
    dec["pairs"][0]["baseline"]["tree_sha256"] = y_pins["strongest"]
    dec["pairs"][0]["baseline"]["expected_tree_sha256"] = y_pins["strongest"]
    dec_path.write_bytes((json.dumps(dec, indent=2, sort_keys=True) + "\n").encode())
    neg = json.loads((ref_root / "path_a" / "negative" / "decision.json").read_bytes())
    pa_wrong = M._path_a_proof(ctx, arm="y12", run_group="d318-y12",
                               root=ref_root / "path_a", neg=neg, cand=dec,
                               core=y_core)
    check("wrong_reference_path_a_artifact_refused",
          pa_wrong.get("ok") is False
          and pa_wrong.get("first_mismatch", [None])[0] == "pins.reference",
          pa_wrong.get("first_mismatch"))

    # path B: tamper the actual sealed candidate decision baseline pin
    bdir = copy_tree(y_root / "run" / "attempt", OUT / "tamper" / "attempt_b")
    bdec_path = bdir / "candidate" / "decision.json"
    bdec = json.loads(bdec_path.read_bytes())
    bdec["pairs"][0]["baseline"]["tree_sha256"] = y_pins["strongest"]
    bdec["pairs"][0]["baseline"]["expected_tree_sha256"] = y_pins["strongest"]
    bdec_path.write_bytes((json.dumps(bdec, indent=2, sort_keys=True) + "\n").encode())
    sealed_b = M.sealed_identity(bdir)
    ev_b = json.loads((bdir / "evidence.json").read_bytes())
    meta_b = F.make_metadata(sealed_b["controller_id"], sealed_b["attempt_id"],
                             arm="y12", epoch=1, prerequisites=[], previous_cut=None)
    try:
        M._build_trial_core(ctx, run_group="d318-y12", arm="y12",
                            strongest_arm="c13", epoch=1, attempt_seq=1,
                            last_attempt_seq=1, prior_records=[],
                            attempt_dir=bdir, sealed=sealed_b, ev=ev_b,
                            expected_meta=meta_b)
        b_wrong = "accepted"
    except M.TrialInvalid as exc:
        b_wrong = exc.field
    except Exception as exc:
        b_wrong = "other:" + str(exc)[:120]
    check("wrong_reference_path_b_artifact_refused",
          b_wrong == "pins.reference", b_wrong)
    RESULTS["wrong_reference"] = {
        "plan": RESULTS["invalid_trials"][-1],
        "path_a_artifact": pa_wrong.get("first_mismatch"),
        "path_b_artifact": b_wrong,
    }

    # ================= 7. save concise proofs for independent inspection =====
    def compact_state(state):
        core = state.get("core", {})
        return {
            "ok": state.get("ok"),
            "trial_identity_digest": state.get("trial_identity_digest"),
            "core_digest": core.get("core_digest"),
            "run_group": core.get("run_group"),
            "arm": core.get("arm"),
            "epoch": core.get("epoch"),
            "attempt_seq": core.get("attempt_seq"),
            "pins": core.get("pins"),
            "pins_digest": core.get("pins_digest"),
            "workload": core.get("workload"),
            "workload_digest": core.get("workload_digest"),
            "ownership_digest": core.get("ownership_digest"),
            "ownership_rows": len((core.get("ownership") or {}).get("rows", [])),
            "timing_digest": core.get("timing_digest"),
            "timing_pairs": len((core.get("timing_axis") or {}).get("pairs", [])),
            "rollback": core.get("rollback"),
            "rollback_digest": core.get("rollback_digest"),
            "attempt_sequence": core.get("attempt_sequence"),
            "attempt_sequence_digest": core.get("attempt_sequence_digest"),
            "path_a": state.get("path_a"),
            "path_b": state.get("path_b"),
            "check": state.get("check"),
        }

    (OUT / "valid_y12_state.json").write_text(
        json.dumps(compact_state(y_state), indent=2, sort_keys=True) + "\n")
    (OUT / "valid_c13_state.json").write_text(
        json.dumps(compact_state(c_state), indent=2, sort_keys=True) + "\n")
    (OUT / "recovery_state.json").write_text(
        json.dumps(compact_state(r_state), indent=2, sort_keys=True) + "\n")
    # failure evidence for tampered artifacts (concise)
    (OUT / "tampered_path_a_decision.json").write_text(
        json.dumps({"arm_identity": dec["arm_identity"],
                    "pair0_baseline_tree": dec["pairs"][0]["baseline"]["tree_sha256"]},
                   indent=2, sort_keys=True) + "\n")
    failures = [c["name"] for c in CHECKS if not c["ok"]]
    wall = (time.perf_counter_ns() - T0) / 1e9
    out_obj = {
        "assignment": "D318",
        "checks": CHECKS,
        "failures": failures,
        "passed": len(CHECKS) - len(failures),
        "total": len(CHECKS),
        "wall_s": round(wall, 3),
        "results": RESULTS,
    }
    (OUT / "cases.json").write_text(
        json.dumps(out_obj, indent=2, sort_keys=True) + "\n")
    lines = ["D318 trial identity harness: %d/%d passed wall=%.3fs"
             % (len(CHECKS) - len(failures), len(CHECKS), wall)]
    for c in CHECKS:
        lines.append("%-4s %-52s %s" % ("OK" if c["ok"] else "FAIL", c["name"],
                                        c["detail"][:110]))
    lines.append("expectation_failures=%s" % (failures or "none"))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

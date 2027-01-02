#!/usr/bin/env python3
"""D286 additive harness: joined observer <-> sealed md4 identity comparison.

Reads pinned md5d/md7/d239/md6/d261 inputs read-only; writes only under work/d286.
L2 synthetic CPU, one core/lock, no service. Exit 0 iff every expectation holds.
"""
from __future__ import annotations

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
    CHECKS.append({"name": name, "ok": bool(cond), "detail": str(detail)[:300]})
    if not cond:
        print("FAIL %-46s %s" % (name, detail))


def fresh(path):
    p = Path(path)
    shutil.rmtree(p, ignore_errors=True)
    p.mkdir(parents=True)
    return p


def stub(name, expect="denied"):
    return M.Case(name, expect, "d286 additive")


def make_receipt(tag, sealed, ledger, *, arm=None, epoch=None, controller=None,
                 attempt_id=None, prerequisites=(), previous_cut=None, pins=None,
                 close=True, prefix_count=None):
    if pins is not None:
        meta = F.make_metadata(controller or sealed["controller_id"],
                               attempt_id or sealed["attempt_id"],
                               arm=sealed.get("arm") if arm is None else arm,
                               epoch=sealed.get("epoch") if epoch is None else epoch,
                               prerequisites=list(prerequisites), previous_cut=previous_cut,
                               pins=pins)
        # manual local receipt writer because F.write_local_attempt validates ORIGINAL_PINS
        receipt = fresh(OUT / "cases" / tag / "receipt")
        ev = {"schema": A.EVIDENCE_SCHEMA, **meta, "result": dict(A.RESULT_CLAIMS)}
        ev_bytes = A.canonical_json(ev) + b"\n"
        recs = A.build_attempt_records(ev, ev_bytes)
        if prefix_count is not None:
            lines = [A.canonical_json(r) + b"\n" for r in recs[:prefix_count]]
            last = A.strict_loads(lines[-1])[0]
            marker = ["attempt_interrupted", last, prefix_count,
                      meta["controller_id"], meta["attempt_id"]]
            lines = lines + [A.canonical_json(marker) + b"\n"]
        else:
            lines = [A.canonical_json(r) + b"\n" for r in recs]
        (receipt / "evidence.json").write_bytes(ev_bytes)
        (receipt / "attempt.jsonl").write_bytes(b"".join(lines))
        ledger.append_open(meta)
        digest = None
        if prefix_count is not None:
            digest = ledger.append_interrupt(meta, receipt)
        elif close:
            digest = ledger.append_close(meta, receipt)
        return meta, receipt, digest

    meta = F.make_metadata(controller or sealed["controller_id"],
                           attempt_id or sealed["attempt_id"],
                           arm=sealed.get("arm") if arm is None else arm,
                           epoch=sealed.get("epoch") if epoch is None else epoch,
                           prerequisites=list(prerequisites), previous_cut=previous_cut)
    receipt = OUT / "cases" / tag / "receipt"
    case = stub(tag)
    if prefix_count is not None:
        digest = M.receipt_and_close(ledger, case, meta, receipt,
                                     interrupted_prefix=prefix_count)
    else:
        digest = M.receipt_and_close(ledger, case, meta, receipt, close=close)
    return meta, receipt, digest


def summary_of_res(res):
    j = res.get("joined_identity") or {}
    return {
        "eligible": bool(res.get("eligible")),
        "first_mismatch": (j.get("first_mismatch") or {}).get("field")
        if j else res.get("first_mismatch"),
        "detail": (j.get("first_mismatch") or {}).get("detail") if j else "",
        "mismatch_fields": list(j.get("mismatch_fields", [])) if j else [],
        "reasons": list(res.get("reasons", []))[:4],
        "compared": {
            k: j.get("compared", {}).get(k)
            for k in ("controller_id", "attempt_id", "arm", "epoch", "pairs",
                      "pair_order", "profile", "receipt", "pins") if j
        },
    }


def build_attempt(tag, arm, *, epoch=1, profile=None, run_id=None, **kw):
    adir = OUT / "attempts" / tag
    fresh(adir)
    t0 = time.perf_counter_ns()
    out = G.run_attempt(M.build_ctx() if False else CTX, arm, adir, epoch,
                        candidate_profile=dict(FAST if profile is None else profile),
                        run_id=run_id or ("d286-" + tag), attempt_id=run_id or ("d286-" + tag),
                        **kw)
    return {"attempt_dir": str(adir), "out": out, "wall_ns": time.perf_counter_ns() - t0}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fresh(OUT / "cases")
    fresh(OUT / "attempts")
    global CTX
    CTX = M.build_ctx()
    ok_pins, missing = M.pins_agree(CTX)
    check("pins_agree", ok_pins, missing)

    # ---------------- valid E1 y12 FAST attempt + observer close ----------------
    e1 = build_attempt("e1", "y12", epoch=1, profile=FAST, run_id="d286-e1")
    attempt1 = Path(e1["attempt_dir"])
    rep1 = G.replay(CTX, attempt1, None, 1, "y12")
    sealed1 = M.sealed_identity(attempt1)
    check("e1_replay_improvement", rep1["verdict"] == "improvement", rep1.get("verdict"))
    check("e1_sealed_ok", sealed1["ok"], sealed1.get("problems"))
    check("e1_sealed_arm_epoch", sealed1["arm"] == "y12" and sealed1["epoch"] == 1)

    # Pair order must include the real BA schedule at odd pair (pair 1) and match md1.
    dec1 = json.loads((attempt1 / "candidate" / "decision.json").read_bytes())
    dec_orders = [p["order"] for p in dec1["pairs"]]
    sealed_orders = [r["order"] for r in sealed1["pair_order"]]
    check("e1_pair_order_schedule",
          sealed_orders == ["AB" if i % 2 == 0 else "BA" for i in range(10)],
          sealed_orders)
    check("e1_pair_order_BA_matches_decision",
          sealed_orders == dec_orders and sealed_orders[1] == "BA"
          and sealed1["order_balance"] == {"AB": 5, "BA": 5},
          (sealed_orders[1], sealed1["order_balance"]))
    check("e1_profile_recipe_agree",
          sealed1["profile"] == FAST and sealed1["profile_digest"]
          == M.canonical_sha(FAST) and sealed1["recipe_digest"]
          == M.canonical_sha([{"pair": i, "candidate_profile": FAST,
                               "interruption_ns": 2_000_000_000, "negative": False,
                               "mutations": []} for i in range(10)]))

    ledger1 = F.ObserverLedger(OUT / "cases" / "e1" / "ledger.jsonl")
    meta1, receipt1, close1 = make_receipt("e1", sealed1, ledger1)
    case1 = stub("e1_valid")
    res1 = M.evaluate_receipt(case1, receipt1, ledger1, meta1, sealed=sealed1)
    s1 = summary_of_res(res1)
    check("e1_joined_eligible", res1.get("eligible") is True and s1["first_mismatch"] is None,
          s1["reasons"])
    check("e1_legacy_evaluate_receipt_still_eligible",
          M.evaluate_receipt(case1, receipt1, ledger1, meta1).get("eligible") is True)
    # independent recomputation of receipt artifact/evidence digests
    jc = res1["joined_identity"]["compared"]
    rec_art = A.digest_dir(receipt1).hex()
    rec_ev = A.sha256_bytes((receipt1 / "evidence.json").read_bytes())
    check("e1_receipt_digests_recomputed",
          jc["receipt"]["artifact_digest"] == rec_art
          and jc["receipt"]["evidence_digest"] == rec_ev
          and jc["controller_id"]["sealed"] == jc["controller_id"]["receipt"]
          and jc["attempt_id"]["sealed"] == jc["attempt_id"]["receipt"]
          and jc["arm"] == {"sealed": "y12", "receipt": "y12"}
          and jc["epoch"] == {"sealed": 1, "receipt": 1}
          and jc["pair_order"]["bound_by_identity"] is True
          and jc["profile"]["bound_by_identity"] is True
          and jc["pair_order"]["receipt_field_present"] is False
          and jc["profile"]["receipt_field_present"] is False)
    RESULTS["e1_valid"] = {"sealed": {k: sealed1[k] for k in (
        "arm", "epoch", "controller_id", "attempt_id", "evidence_digest",
        "attempt_dir_digest", "pair_order_digest", "profile_digest",
        "recipe_digest", "results_digest", "order_balance")},
        "joined": s1, "close_digest": close1}

    # ---------------- M11 arm swap: sealed y12, receipt arm c13 ----------------
    ledger_swap = F.ObserverLedger(OUT / "cases" / "m11" / "ledger.jsonl")
    meta_swap, receipt_swap, _ = make_receipt("m11", sealed1, ledger_swap, arm="c13")
    legacy_swap = M.evaluate_receipt(stub("m11_legacy"), receipt_swap, ledger_swap,
                                     meta_swap)
    res_swap = M.evaluate_receipt(stub("m11"), receipt_swap, ledger_swap, meta_swap,
                                  sealed=sealed1)
    ss = summary_of_res(res_swap)
    check("m11_legacy_reproduces_red", legacy_swap.get("eligible") is True,
          legacy_swap.get("reasons"))
    check("m11_joined_refused", res_swap.get("eligible") is False)
    check("m11_first_mismatch_is_arm", ss["first_mismatch"] == "arm"
          and "c13" in ss["detail"] and "y12" in ss["detail"], ss)
    check("m11_reason_names_arm",
          any("joined_identity: arm:" in r for r in res_swap.get("reasons", [])),
          res_swap.get("reasons"))
    try:
        G.replay(CTX, attempt1, None, 1, "c13")
        md4_src = {"rejected": False}
    except G.Invalid as exc:
        md4_src = {"rejected": True, "gates": list(exc.gates),
                   "detail": "; ".join("%s: %s" % x for x in exc.failures[:2])}
    check("m11_md4_replay_recipe_binding",
          md4_src.get("rejected") and "recipe_binding" in md4_src.get("gates", []),
          md4_src)
    RESULTS["m11_arm_swap"] = {"joined": ss, "legacy_eligible": bool(legacy_swap.get("eligible")),
                               "md4_replay_other_arm": md4_src}

    # ---------------- same arm, different attempt ----------------
    e1b = build_attempt("e1b", "y12", epoch=1, profile=FAST, run_id="d286-e1b")
    attempt1b = Path(e1b["attempt_dir"])
    rep1b = G.replay(CTX, attempt1b, None, 1, "y12")
    sealed1b = M.sealed_identity(attempt1b)
    same_public = all(sealed1[k] == sealed1b[k] for k in
                      ("arm", "epoch", "pairs", "pair_order", "pair_order_digest",
                       "profile", "profile_digest", "order_balance"))
    check("same_arm_diff_attempt_public_fields_equal",
          same_public and rep1b["verdict"] == "improvement" and sealed1b["ok"])
    check("same_arm_diff_attempt_ids_differ",
          sealed1["controller_id"] != sealed1b["controller_id"]
          and sealed1["attempt_id"] != sealed1b["attempt_id"]
          and sealed1["evidence_digest"] != sealed1b["evidence_digest"])
    ledger1b = F.ObserverLedger(OUT / "cases" / "e1b" / "ledger.jsonl")
    meta1b, receipt1b, _ = make_receipt("e1b", sealed1b, ledger1b)
    res_b = M.evaluate_receipt(stub("diff_attempt_b"), receipt1b, ledger1b, meta1b,
                               sealed=sealed1)
    res_a = M.evaluate_receipt(stub("diff_attempt_a"), receipt1, ledger1, meta1,
                               sealed=sealed1b)
    sb, sa = summary_of_res(res_b), summary_of_res(res_a)
    check("same_arm_diff_attempt_refused_both_ways",
          not sb["eligible"] and not sa["eligible"]
          and "controller_id" in sb["mismatch_fields"]
          and "attempt_id" in sb["mismatch_fields"]
          and "controller_id" in sa["mismatch_fields"]
          and "attempt_id" in sa["mismatch_fields"]
          and sb["first_mismatch"] == "controller_id" and sa["first_mismatch"] == "controller_id",
          (sb, sa))
    RESULTS["same_arm_diff_attempt"] = {"b_against_a": sb, "a_against_b": sa,
                                        "ids_a": [sealed1["controller_id"], sealed1["attempt_id"]],
                                        "ids_b": [sealed1b["controller_id"], sealed1b["attempt_id"]]}

    # ---------------- swapped roles: sealed c13 / receipt y12 + valid c13 ----------------
    c13 = build_attempt("c13", "c13", epoch=1, profile=FAST, run_id="d286-c13")
    attempt_c13 = Path(c13["attempt_dir"])
    rep_c13 = G.replay(CTX, attempt_c13, None, 1, "c13")
    sealed_c13 = M.sealed_identity(attempt_c13)
    check("c13_replay_ok", rep_c13["verdict"] == "improvement" and sealed_c13["ok"])
    ledger_c13_ok = F.ObserverLedger(OUT / "cases" / "c13_ok" / "ledger.jsonl")
    meta_c13, receipt_c13, _ = make_receipt("c13_ok", sealed_c13, ledger_c13_ok)
    res_c13_ok = M.evaluate_receipt(stub("c13_ok"), receipt_c13, ledger_c13_ok, meta_c13,
                                    sealed=sealed_c13)
    check("c13_valid_observer_close_eligible", res_c13_ok.get("eligible") is True,
          res_c13_ok.get("reasons"))
    ledger_c13_swap = F.ObserverLedger(OUT / "cases" / "c13_swap" / "ledger.jsonl")
    meta_c13_swap, receipt_c13_swap, _ = make_receipt(
        "c13_swap", sealed_c13, ledger_c13_swap, arm="y12")
    res_c13_swap = M.evaluate_receipt(stub("c13_swap"), receipt_c13_swap,
                                      ledger_c13_swap, meta_c13_swap, sealed=sealed_c13)
    scs = summary_of_res(res_c13_swap)
    check("swapped_roles_y12_receipt_for_c13_refused",
          not scs["eligible"] and scs["first_mismatch"] == "arm"
          and "y12" in scs["detail"] and "c13" in scs["detail"], scs)
    try:
        G.replay(CTX, attempt_c13, None, 1, "y12")
        c13_src = {"rejected": False}
    except G.Invalid as exc:
        c13_src = {"rejected": True, "gates": list(exc.gates)}
    check("swapped_roles_md4_replay_recipe_binding",
          c13_src.get("rejected") and "recipe_binding" in c13_src.get("gates", []),
          c13_src)
    check("c13_public_identity_same_except_arm_and_digests",
          sealed_c13["pair_order_digest"] == sealed1["pair_order_digest"]
          and sealed_c13["profile_digest"] == sealed1["profile_digest"]
          and sealed_c13["arm"] == "c13")
    RESULTS["swapped_roles"] = {"y12_for_c13": scs, "c13_valid_eligible":
                                bool(res_c13_ok.get("eligible")),
                                "md4_replay_other_arm": c13_src}

    # ---------------- replayed close ----------------
    lines1 = ledger1.path.read_bytes().splitlines(keepends=True)
    dup_ledger = fresh(OUT / "cases" / "replay_close") / "ledger_dup.jsonl"
    dup_ledger.write_bytes(b"".join(lines1 + [lines1[-1]]))
    res_dup = M.joined_identity(sealed1, receipt1, dup_ledger)
    check("replayed_close_duplicate_ledger_refused",
          not res_dup["ok"] and res_dup["first_mismatch"]["field"] == "ledger",
          res_dup["first_mismatch"])

    # M8-style reuse: append_open same identity on existing ledger -> observer refuses
    try:
        ledger1.append_open(meta1)
        m8_refused = {"refused": False}
    except (F.ObserverRefused, ValueError) as exc:
        m8_refused = {"refused": True, "detail": str(exc)[:160]}
    check("replayed_identity_open_refused", m8_refused["refused"], m8_refused)

    # old close over reformatted receipt bytes (same fields, different bytes/journal)
    reform = fresh(OUT / "cases" / "replay_close" / "reformatted")
    ev1 = json.loads((receipt1 / "evidence.json").read_bytes())
    ev_reform = (json.dumps(ev1, indent=2, sort_keys=True) + "\n").encode()
    recs_reform = A.build_attempt_records(ev1, ev_reform)
    (reform / "evidence.json").write_bytes(ev_reform)
    (reform / "attempt.jsonl").write_bytes(
        b"".join(A.canonical_json(r) + b"\n" for r in recs_reform))
    reform_ledger = fresh(OUT / "cases" / "replay_close" / "reformatted_ledger") / "ledger.jsonl"
    reform_ledger.write_bytes(ledger1.path.read_bytes())
    res_reform = M.joined_identity(sealed1, reform, reform_ledger)
    check("replayed_close_over_reformatted_receipt_refused",
          not res_reform["ok"]
          and res_reform["first_mismatch"]["field"] in
          ("receipt.artifact_digest", "receipt.evidence_digest")
          and "receipt.artifact_digest" in res_reform["mismatch_fields"]
          and "receipt.evidence_digest" in res_reform["mismatch_fields"],
          res_reform["first_mismatch"])
    RESULTS["replayed_close"] = {
        "duplicate_ledger": res_dup["first_mismatch"],
        "identity_reuse_open": m8_refused,
        "reformatted_receipt": res_reform["first_mismatch"],
    }

    # ---------------- stale metadata: profile / pair order / pins ----------------
    # (a) stale profile: receipt bound to FAST vs sealed default profile attempt
    e1_def = build_attempt("e1_default", "y12", epoch=1, profile={}, run_id="d286-e1-default")
    attempt_def = Path(e1_def["attempt_dir"])
    rep_def = G.replay(CTX, attempt_def, None, 1, "y12")
    sealed_def = M.sealed_identity(attempt_def)
    check("default_profile_sealed_ok",
          sealed_def["ok"] and sealed_def["profile"] == {} and sealed_def["arm"] == "y12"
          and sealed_def["pair_order_digest"] == sealed1["pair_order_digest"]
          and sealed_def["profile_digest"] != sealed1["profile_digest"]
          and sealed_def["controller_id"] != sealed1["controller_id"]
          and rep_def.get("verdict") in ("improvement", "no_change", "inconclusive"),
          (sealed_def.get("problems"), rep_def.get("verdict")))
    ledger_def = F.ObserverLedger(OUT / "cases" / "default_ok" / "ledger.jsonl")
    meta_def, receipt_def, _ = make_receipt("default_ok", sealed_def, ledger_def)
    res_def_ok = M.evaluate_receipt(stub("def_ok"), receipt_def, ledger_def, meta_def,
                                    sealed=sealed_def)
    check("default_profile_valid_receipt_eligible", res_def_ok.get("eligible") is True,
          res_def_ok.get("reasons"))
    res_stale_prof = M.evaluate_receipt(stub("stale_profile"), receipt1, ledger1, meta1,
                                        sealed=sealed_def)
    ssp = summary_of_res(res_stale_prof)
    check("stale_profile_refused_by_identity_binding",
          not ssp["eligible"] and ssp["first_mismatch"] == "controller_id"
          and "attempt_id" in ssp["mismatch_fields"]
          and ssp["compared"]["profile"]["profile_digest"]
          == sealed_def["profile_digest"]
          and ssp["compared"]["profile"]["bound_by_identity"] is False, ssp)

    # (b) swapped pair order inside sealed evidence
    po_dir = fresh(OUT / "cases" / "stale_pair_order" / "attempt")
    shutil.copytree(attempt1, po_dir / "src")
    po_att = po_dir / "src"
    evp = json.loads((po_att / "evidence.json").read_bytes())
    evp["recipe"][0], evp["recipe"][1] = evp["recipe"][1], evp["recipe"][0]
    (po_att / "evidence.json").write_bytes(
        (json.dumps(evp, indent=2, sort_keys=True) + "\n").encode())
    sealed_po = M.sealed_identity(po_att)
    check("stale_pair_order_sealed_flags_pair_order",
          sealed_po["ok"] is False
          and any(p[0] == "pair_order" for p in sealed_po["problems"]),
          sealed_po.get("problems"))
    res_po = M.joined_identity(sealed_po, receipt1, ledger1)
    check("stale_pair_order_joined_refused",
          not res_po["ok"] and res_po["first_mismatch"]["field"] == "pair_order",
          res_po["first_mismatch"])
    # exact md4 replay_content canonical-recipe predicate on the tampered evidence
    plan_po = {"pairs": evp["pairs"], "candidate_profile": evp["candidate_profile"],
               "interruption_ns": evp["interruption_ns"],
               "recipe": G.canonical_plan(evp["pairs"], evp["candidate_profile"],
                                          evp["interruption_ns"],
                                          {r["pair"]: r["mutations"]
                                           for r in evp["recipe"]})}
    check("stale_pair_order_md4_recipe_binding_false",
          not G.strict_equal(evp["recipe"], plan_po["recipe"]))

    # (c) stale pins: custom (non-original) pins receipt/ledger
    custom_pins = dict(A.ORIGINAL_PINS)
    custom_pins["manifest"] = "0" * 64
    ledger_pins = F.ObserverLedger(OUT / "cases" / "stale_pins" / "ledger.jsonl",
                                   pins=custom_pins)
    meta_pins, receipt_pins, _ = make_receipt("stale_pins", sealed1, ledger_pins,
                                              pins=custom_pins)
    res_pins = M.joined_identity(sealed1, receipt_pins, ledger_pins)
    check("stale_pins_refused",
          not res_pins["ok"] and res_pins["first_mismatch"]["field"] == "pins",
          res_pins["first_mismatch"])
    RESULTS["stale_metadata"] = {
        "stale_profile": ssp,
        "stale_pair_order": res_po["first_mismatch"],
        "stale_pins": res_pins["first_mismatch"],
        "default_profile_valid": bool(res_def_ok.get("eligible")),
    }

    # ---------------- interrupted E2/E3 + fresh epoch-2 recovery ----------------
    ledger_rec = F.ObserverLedger(OUT / "cases" / "recovery" / "ledger.jsonl")
    c_i2 = M.Case("d286_E2_stop_mid_emission", "denied", "stop_after=candidate")
    e2 = M.run_interrupted(CTX, c_i2, OUT / "cases" / "recovery" / "e2",
                           stage="candidate", prefix_count=8, ledger=ledger_rec,
                           run_id="d286-e2")
    check("e2_interrupted_denied", e2 is not None and not c_i2.eligible
          and c_i2.first_missing()["gate"] == "interruption")
    e2_attempt = Path(e2["attempt_dir"])
    sealed_e2 = M.sealed_identity(e2_attempt)
    res_e2 = M.joined_identity(sealed_e2, OUT / "cases" / "recovery" / "e2" / "receipt",
                               ledger_rec)
    check("e2_joined_refused_missing_evidence",
          not res_e2["ok"] and res_e2["first_mismatch"]["field"] == "sealed_evidence",
          res_e2["first_mismatch"])

    c_i3 = M.Case("d286_E3_stop_after_sealing", "denied", "stop_after=sealed")
    e3 = M.run_interrupted(CTX, c_i3, OUT / "cases" / "recovery" / "e3",
                           stage="sealed", prefix_count=22, ledger=ledger_rec,
                           run_id="d286-e3")
    check("e3_interrupted_denied", e3 is not None and not c_i3.eligible
          and c_i3.first_missing()["gate"] == "interruption")
    e3_attempt = Path(e3["attempt_dir"])
    sealed_e3 = M.sealed_identity(e3_attempt)
    res_e3 = M.joined_identity(sealed_e3, OUT / "cases" / "recovery" / "e3" / "receipt",
                               ledger_rec)
    check("e3_joined_refused_no_close",
          not res_e3["ok"]
          and any(f in ("ledger.close", "receipt_journal")
                  for f in res_e3["mismatch_fields"]),
          res_e3["first_mismatch"])
    try:
        G.replay(CTX, e3_attempt, None, 1, "y12")
        e3_replay = {"rejected": False}
    except G.Invalid as exc:
        e3_replay = {"rejected": True, "gates": list(exc.gates),
                     "detail": "; ".join("%s: %s" % x for x in exc.failures[:1])}
    check("e3_replay_refused", e3_replay["rejected"], e3_replay)

    cut = bytes.fromhex(e2["previous_cut"])
    proof = G.proof_expected(CTX.a114, 1, cut, 2)
    e4 = build_attempt("e4_recovery", "y12", epoch=2, profile=FAST,
                       run_id="d286-e4", previous_cut=cut, proof=proof,
                       interrupted_dir=e2_attempt)
    attempt4 = Path(e4["attempt_dir"])
    rep4 = G.replay(CTX, attempt4, e2_attempt, 2, "y12")
    sealed4 = M.sealed_identity(attempt4)
    check("e4_fresh_recovery_sealed_ok",
          sealed4["ok"] and rep4["verdict"] == "improvement"
          and sealed4["arm"] == "y12" and sealed4["epoch"] == 2
          and sealed4["previous_cut_md4"] == cut.hex()
          and sealed4["controller_id"] != sealed1["controller_id"]
          and sealed4["attempt_id"] != sealed1["attempt_id"]
          and sealed4["pair_order_digest"] == sealed1["pair_order_digest"]
          and sealed4["profile_digest"] == sealed1["profile_digest"], sealed4.get("problems"))
    meta4, receipt4, _ = make_receipt(
        "recovery_e4", sealed4, ledger_rec,
        prerequisites=[e2["observer_interrupt_digest"]],
        previous_cut=e2["observer_cut"])
    res4 = M.evaluate_receipt(stub("e4_valid"), receipt4, ledger_rec, meta4,
                              sealed=sealed4)
    s4 = summary_of_res(res4)
    check("e4_fresh_recovery_joined_eligible",
          res4.get("eligible") is True and s4["first_mismatch"] is None
          and s4["compared"]["epoch"] == {"sealed": 2, "receipt": 2}
          and s4["compared"]["arm"] == {"sealed": "y12", "receipt": "y12"}
          and s4["compared"]["pair_order"]["sealed_pair_order"][1]["order"] == "BA",
          s4.get("reasons"))

    # stale epoch receipt: same controller/attempt/arm IDs as sealed E4, epoch 1
    ledger_epoch = F.ObserverLedger(OUT / "cases" / "stale_epoch" / "ledger.jsonl")
    meta_ep, receipt_ep, _ = make_receipt("stale_epoch", sealed4, ledger_epoch, epoch=1)
    res_ep = M.evaluate_receipt(stub("stale_epoch"), receipt_ep, ledger_epoch, meta_ep,
                                sealed=sealed4)
    sep = summary_of_res(res_ep)
    check("stale_epoch_refused",
          not sep["eligible"] and sep["first_mismatch"] == "epoch"
          and sep["detail"].find("1") >= 0 and sep["detail"].find("2") >= 0, sep)

    # stale previous_cut metadata in receipt evidence vs ledger
    sp_receipt = fresh(OUT / "cases" / "stale_prior" / "receipt")
    shutil.copytree(receipt4, sp_receipt / "src")
    sp_ev = json.loads((sp_receipt / "src" / "evidence.json").read_bytes())
    sp_ev["previous_cut"] = "f" * 64
    (sp_receipt / "src" / "evidence.json").write_bytes(
        (json.dumps(sp_ev, sort_keys=True, separators=(",", ":")) + "\n").encode())
    res_sp = M.joined_identity(sealed4, sp_receipt / "src", ledger_rec)
    check("stale_previous_cut_refused",
          not res_sp["ok"] and res_sp["first_mismatch"]["field"].startswith("ledger."),
          res_sp["first_mismatch"])
    RESULTS["recovery"] = {
        "e2_first": res_e2["first_mismatch"], "e3_first": res_e3["first_mismatch"],
        "e3_replay": e3_replay, "e4_joined": s4,
        "stale_epoch": sep, "stale_previous_cut": res_sp["first_mismatch"],
    }

    # ---------------- finish ----------------
    failures = [c["name"] for c in CHECKS if not c["ok"]]
    wall = (time.perf_counter_ns() - T0) / 1e9
    out_obj = {
        "assignment": "D286",
        "checks": CHECKS,
        "failures": failures,
        "passed": len(CHECKS) - len(failures),
        "total": len(CHECKS),
        "wall_s": round(wall, 3),
        "results": RESULTS,
    }
    (OUT / "cases.json").write_text(json.dumps(out_obj, indent=2, sort_keys=True) + "\n")
    lines = ["D286 joined identity harness: %d/%d passed wall=%.3fs"
             % (len(CHECKS) - len(failures), len(CHECKS), wall)]
    for c in CHECKS:
        lines.append("%-4s %-48s %s" % ("OK" if c["ok"] else "FAIL", c["name"],
                                        c["detail"][:100]))
    lines.append("expectation_failures=%s" % (failures or "none"))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

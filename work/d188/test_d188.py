#!/usr/bin/env python3
"""Standalone d188 regressions for md1_controller pair predicates.

Run against a private md1 root (baseline or patched):
  python3 -B work/d188/test_d188.py work/d188/baseline/md1
Every check is a repaired-behaviour assertion; the baseline copy must fail the
negative cases and the patched copy must pass all cases plus the 41 prior tests.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "src"))

import md1_controller as mc  # noqa: E402
import md1_fixture as fx  # noqa: E402

MANIFEST = ROOT / "manifest/comparison_manifest.json"
RULES = ROOT / "manifest/decision_rules.json"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
MANIFEST_OBJ, RULES_OBJ, PROBLEMS = mc.load_and_verify(MANIFEST, RULES)
FAST = {"base_period_ns": 18_000_000}
NOISE = 0.001  # synthetic decision input for standalone scoring checks only


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


def tempdir():
    return tempfile.TemporaryDirectory(dir=str(ARTIFACTS))


def run_cmp(profile=None, interruption_ns=mc.DEFAULT_INTERRUPTION_NS, negative=False,
            pairs=None, noise_band=None):
    with tempdir() as td:
        return mc.run_comparison(MANIFEST_OBJ, RULES_OBJ, "y12", Path(td), profile,
                                 interruption_ns, negative=negative, pairs=pairs,
                                 run_id="d188", noise_band=noise_band)


def expect_rejected(dec, gate_name, pair_count=10):
    expect(dec.get("outcome") not in ("change", "no_change"),
           "accepted outcome %r (%s)" % (dec.get("outcome"), dec.get("reason")))
    expect(dec.get("usable_pairs") == 0,
           "usable_pairs=%r expected 0" % (dec.get("usable_pairs"),))
    expect(dec.get("invalid_pairs") == pair_count,
           "invalid_pairs=%r expected %d" % (dec.get("invalid_pairs"), pair_count))
    expect(len(dec.get("pairs", [])) == pair_count, "missing pairs in decision")
    for p in dec["pairs"]:
        expect(p["status"] == "invalid", "pair %r status %r" % (p["pair"], p["status"]))
        expect(p["ratio"] is None and p["log_ratio"] is None,
               "pair %r was scored despite failed predicate" % (p["pair"],))
        expect(p["gates"].get(gate_name) is False,
               "pair %r gate %s=%r problems=%r"
               % (p["pair"], gate_name, p["gates"].get(gate_name), p["problems"]))


def t01_load():
    expect(PROBLEMS == [], "manifest/rules problems: %r" % (PROBLEMS,))


def t02_valid_negative_control():
    dec = run_cmp(negative=True)
    expect(dec["outcome"] == "no_change", "neg outcome %r" % (dec["outcome"],))
    expect(dec["usable_pairs"] == 10 and dec["invalid_pairs"] == 0
           and dec["incomplete_pairs"] == 0,
           "neg counts usable=%r invalid=%r incomplete=%r"
           % (dec["usable_pairs"], dec["invalid_pairs"], dec["incomplete_pairs"]))
    expect(dec["plan"]["order_balance"] == {"AB": 5, "BA": 5},
           "order balance %r" % (dec["plan"]["order_balance"],))
    for p in dec["pairs"]:
        expect(p["status"] == "ok", "pair %r status %r" % (p["pair"], p["status"]))
        expect(all(p["gates"].values()), "pair %r gates %r" % (p["pair"], p["gates"]))
        expect(p["ratio"] is not None and p["log_ratio"] is not None,
               "valid pair %r not scored" % (p["pair"],))
    return "usable 10/10, outcome no_change"


def t03_valid_positive_and_regression():
    pos = run_cmp(FAST, noise_band=NOISE)
    expect(pos["outcome"] == "change" and pos["direction"] == "improvement",
           "positive control: %r/%r (%s)" % (pos["outcome"], pos.get("direction"),
                                             pos.get("reason")))
    expect(pos["usable_pairs"] == 10, "positive usable=%r" % (pos["usable_pairs"],))
    reg = run_cmp({"base_period_ns": 22_000_000}, noise_band=NOISE)
    expect(reg["outcome"] == "change" and reg["direction"] == "regression",
           "regression control: %r/%r (%s)" % (reg["outcome"], reg.get("direction"),
                                               reg.get("reason")))
    expect(reg["usable_pairs"] == 10, "regression usable=%r" % (reg["usable_pairs"],))
    return "improvement and regression both change, 10/10 usable"


def t04_shared_history_fails_closed():
    dec = run_cmp(FAST | {"violation": "shared_history"}, noise_band=NOISE)
    expect_rejected(dec, "independent_histories")
    return "0/10 usable, independent_histories false"


def t05_cross_arm_cache_fails_closed():
    dec = run_cmp(FAST | {"violation": "cross_arm_cache"}, noise_band=NOISE)
    expect_rejected(dec, "cache_separation")
    return "0/10 usable, cache_separation false"


def t06_zero_gap_candidate_fails_closed():
    dec = run_cmp(FAST, interruption_ns=0, noise_band=NOISE)
    expect_rejected(dec, "interruption")
    return "0/10 usable, interruption false"


def t07_zero_gap_negative_control_fails_closed():
    dec = run_cmp(interruption_ns=0, negative=True)
    expect_rejected(dec, "interruption")
    with tempdir() as td:
        full = mc.run_full(MANIFEST_OBJ, RULES_OBJ, "y12", Path(td), FAST,
                           interruption_ns=0, run_id="d188-negzero")
    expect(full.get("outcome") not in ("change", "no_change"),
           "run_full with zero-gap negative control returned %r" % (full.get("outcome"),))
    expect("direction" not in full or full.get("direction") is None,
           "run_full emitted a direction after failed negative control")
    return "negative control rejected; run_full outcome %r" % (full.get("outcome"),)


def t08_overlap_negative_gap_fails_closed():
    dec = run_cmp(FAST, interruption_ns=-1_000_000_000, noise_band=NOISE)
    expect_rejected(dec, "no_overlap")
    for p in dec["pairs"]:
        expect(p["gates"].get("interruption") is False,
               "pair %r interruption true with negative gap" % (p["pair"],))
    return "0/10 usable, no_overlap and interruption false"


def t09_history_tokens_one_fails_closed():
    dec = run_cmp(FAST | {"history_tokens": 1}, noise_band=NOISE)
    expect_rejected(dec, "history_counts")
    return "0/10 usable, history_counts false"


def t10_stream_count_mismatch_fails_closed():
    dec = run_cmp(FAST | {"streams": 1}, noise_band=NOISE)
    expect_rejected(dec, "history_counts")
    return "0/10 usable, history_counts false"


def t11_negative_profile_violation_fails_closed():
    dec = run_cmp(FAST | {"violation": "shared_history"},
                  negative=True, noise_band=NOISE)
    expect_rejected(dec, "independent_histories")
    return "negative path rejects shared history"


def t12_arm_history_validation():
    tree = MANIFEST_OBJ["original"]["tree_sha256"]

    run = fx.make_arm("original", tree, 0, "baseline", 1, 12345, {})
    run["declared"]["history_tokens"] = [4096]  # 2 streams declared
    out = mc.analyse_arm(run, tree, RULES_OBJ)
    expect(out["status"] == "invalid", "declared history length status %r" % out["status"])
    expect(out["gates"].get("history_declared") is False,
           "history_declared gate %r" % out["gates"].get("history_declared"))

    run2 = fx.make_arm("original", tree, 0, "baseline", 1, 12345, {})
    run2["history_ids"][1] = run2["history_ids"][0]
    out2 = mc.analyse_arm(run2, tree, RULES_OBJ)
    expect(out2["status"] == "invalid", "duplicate history id status %r" % out2["status"])
    expect(out2["gates"].get("history_identities") is False,
           "history_identities gate %r" % out2["gates"].get("history_identities"))

    run3 = fx.make_arm("original", tree, 0, "baseline", 1, 12345, {})
    pend = next(e for e in run3["events"]
                if e["stream"] == 0 and e["kind"] == "prefill_end")
    pend["reused"] = 0  # now reused + executed != input_count
    out3 = mc.analyse_arm(run3, tree, RULES_OBJ)
    expect(out3["status"] == "invalid", "prefill mismatch status %r" % out3["status"])
    expect(out3["gates"].get("prefill_counts") is False,
           "prefill_counts gate %r" % out3["gates"].get("prefill_counts"))
    return "declared count, duplicate identity, prefill conservation invalidate arm"


def t13_missing_field_still_incomplete():
    with tempdir() as td:
        res = mc.evaluate_pair(MANIFEST_OBJ, RULES_OBJ, "y12", 0,
                               {"violation": "missing_field"},
                               mc.DEFAULT_INTERRUPTION_NS)
    expect(res["candidate"]["gates"]["required_fields"] is False,
           "missing_field required_fields gate true")
    expect(res["candidate"]["status"] == "incomplete",
           "candidate status %r" % res["candidate"]["status"])
    expect(res["status"] == "incomplete", "pair status %r" % res["status"])
    return "missing required field remains incomplete, not invalid"


def t14_direct_pair_result_fail_closed():
    res = mc.evaluate_pair(MANIFEST_OBJ, RULES_OBJ, "y12", 0, FAST,
                           mc.DEFAULT_INTERRUPTION_NS)
    base, cand = res["baseline"], res["candidate"]
    expect(res["status"] == "ok", "clean pair status %r" % res["status"])
    for key in ("independent_histories", "cache_separation", "no_overlap",
                "interruption", "order_schedule", "history_counts"):
        expect(res["gates"].get(key) is True, "clean gate %s=%r" % (key, res["gates"].get(key)))

    bad_order = mc.pair_result(0, "BA", base, cand, mc.DEFAULT_INTERRUPTION_NS)
    expect(bad_order["status"] == "invalid"
           and bad_order["gates"].get("order_schedule") is False
           and bad_order["ratio"] is None,
           "reversed schedule not rejected: %r" % (bad_order["gates"],))

    swapped = mc.pair_result(0, "AB", cand, base, mc.DEFAULT_INTERRUPTION_NS)
    expect(swapped["status"] == "invalid"
           and swapped["gates"].get("no_overlap") is False
           and swapped["ratio"] is None,
           "unordered arm extents not rejected: %r" % (swapped["gates"],))

    zero = mc.pair_result(0, "AB", base, cand, 0)
    expect(zero["status"] == "invalid" and zero["gates"].get("interruption") is False
           and zero["ratio"] is None,
           "zero interruption pair result status %r" % zero["status"])

    overlap = dict(base)
    overlap["history_ids"] = list(cand["history_ids"])
    shared = mc.pair_result(0, "AB", overlap, cand, mc.DEFAULT_INTERRUPTION_NS)
    expect(shared["status"] == "invalid"
           and shared["gates"].get("independent_histories") is False
           and shared["ratio"] is None and shared["log_ratio"] is None,
           "failed isolation gate still scored: status=%r" % shared["status"])
    return "schedule, temporal order, interruption, isolation all reject before score"


def t15_between_pair_interruption_layout():
    built0 = mc.build_pair(MANIFEST_OBJ, RULES_OBJ, "y12", 0, FAST,
                           mc.DEFAULT_INTERRUPTION_NS)
    built1 = mc.build_pair(MANIFEST_OBJ, RULES_OBJ, "y12", 1, FAST,
                           mc.DEFAULT_INTERRUPTION_NS)
    lo0 = min(min(e["time_ns"] for e in built0["base"]["events"]),
              min(e["time_ns"] for e in built0["cand"]["events"]))
    hi0 = max(max(e["time_ns"] for e in built0["base"]["events"]),
              max(e["time_ns"] for e in built0["cand"]["events"]))
    lo1 = min(min(e["time_ns"] for e in built1["base"]["events"]),
              min(e["time_ns"] for e in built1["cand"]["events"]))
    expect(lo1 - hi0 >= mc.DEFAULT_INTERRUPTION_NS,
           "pair1 min %d - pair0 max %d = %d < interruption %d"
           % (lo1, hi0, lo1 - hi0, mc.DEFAULT_INTERRUPTION_NS))
    dec = run_cmp(negative=True)
    extents = []
    for p in dec["pairs"]:
        lo = min(p["baseline"]["min_event_ns"], p["candidate"]["min_event_ns"])
        hi = max(p["baseline"]["max_event_ns"], p["candidate"]["max_event_ns"])
        extents.append((lo, hi))
    for a, b in zip(extents, extents[1:]):
        expect(b[0] - a[1] >= mc.DEFAULT_INTERRUPTION_NS,
               "between-pair gap %d < %d" % (b[0] - a[1], mc.DEFAULT_INTERRUPTION_NS))
    return "pair 0 ends before pair 1 by >= interruption"


def t16_preserved_gate_semantics():
    # existing selftest gate expectations that must remain
    with tempdir() as td:
        res = mc.evaluate_pair(MANIFEST_OBJ, RULES_OBJ, "y12", 1,
                               {"violation": "overrun"}, mc.DEFAULT_INTERRUPTION_NS)
    expect(res["gates"]["no_overlap"] is False and res["gates"]["interruption"] is False,
           "overrun overlap gates changed: %r" % (res["gates"],))
    with tempdir() as td:
        res2 = mc.evaluate_pair(MANIFEST_OBJ, RULES_OBJ, "y12", 0,
                                {"violation": "restore_failed"},
                                mc.DEFAULT_INTERRUPTION_NS)
    expect(res2["candidate"]["status"] == "failed" and res2["status"] == "invalid",
           "restore failure status changed: %r/%r"
           % (res2["candidate"]["status"], res2["status"]))
    return "existing overrun and restoration gate semantics preserved"


TESTS = [
    ("T01 manifest/rules load", t01_load),
    ("T02 valid negative control", t02_valid_negative_control),
    ("T03 valid positive/regression", t03_valid_positive_and_regression),
    ("T04 shared history fail closed", t04_shared_history_fails_closed),
    ("T05 cross-arm cache fail closed", t05_cross_arm_cache_fails_closed),
    ("T06 zero gap candidate fail closed", t06_zero_gap_candidate_fails_closed),
    ("T07 zero gap negative fail closed", t07_zero_gap_negative_control_fails_closed),
    ("T08 overlap negative gap fail closed", t08_overlap_negative_gap_fails_closed),
    ("T09 history_tokens=1 fail closed", t09_history_tokens_one_fails_closed),
    ("T10 stream count mismatch fail closed", t10_stream_count_mismatch_fails_closed),
    ("T11 negative profile violation fail closed", t11_negative_profile_violation_fails_closed),
    ("T12 arm history validation", t12_arm_history_validation),
    ("T13 missing field remains incomplete", t13_missing_field_still_incomplete),
    ("T14 direct pair_result fail closed", t14_direct_pair_result_fail_closed),
    ("T15 between-pair interruption layout", t15_between_pair_interruption_layout),
    ("T16 existing gate semantics", t16_preserved_gate_semantics),
]


def main():
    failed = 0
    for name, fn in TESTS:
        try:
            detail = fn()
            print("PASS %s: %s" % (name, detail))
        except Exception as exc:
            failed += 1
            print("FAIL %s: %s: %s" % (name, type(exc).__name__, exc))
    print("SUMMARY %d total, %d passed, %d failed" % (len(TESTS), len(TESTS) - failed, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

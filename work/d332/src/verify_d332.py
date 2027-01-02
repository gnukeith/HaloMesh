#!/usr/bin/env python3
"""D332 verifier: baseline red residual pins, fixed candidate matrix, D324 green preservation, cost."""
import json, pathlib, re, sys

W = pathlib.Path(__file__).resolve().parent.parent
OUT = W / "out"
checks = 0
fails = []

def ck(c, m):
    global checks
    checks += 1
    if not c:
        fails.append(m)

KEYS = {"case","verdict","stage","sub","ordinal","rank","local","words","n1","n2","n3"}

def load(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

EXPECT = {
    "d332_burst72_equal": ("EQUAL","none","-",-1,-1,-1),
    "d332_residual_slot_id_swap": ("MISMATCH","completeness","stream_identity",0,-1,0),
    "d332_residual_duplicate_slot_id": ("UNKNOWN","completeness","stream_identity",7,-1,7),
    "d332_residual_nonempty_rows_empty_slots": ("UNKNOWN","completeness","stream_slots",0,-1,4),
    "d332_residual_json_ordinal_fields": ("MISMATCH","history_state","frame_ordinal",0,-1,0),
    "d332_sparse_round_local_equal": ("EQUAL","none","-",-1,-1,-1),
    "d332_sparse_order_change": ("MISMATCH","completeness","stream_identity",2,-1,0),
    "d332_owner_order_change": ("MISMATCH","completeness","stream_identity",0,-1,1),
    "d332_slot_record_reorder": ("MISMATCH","completeness","stream_identity",0,-1,0),
    "d332_mini_plain_equal": ("EQUAL","none","-",-1,-1,-1),
    "d332_mini_slot_order_swap": ("MISMATCH","completeness","stream_identity",1,-1,0),
    "d332_mini_owner_mismatch": ("MISMATCH","completeness","stream_identity",3,-1,1),
    "d332_mini_slot_reorder": ("MISMATCH","completeness","stream_identity",2,-1,0),
    "d332_parsed_slots_base_equal": ("EQUAL","none","-",-1,-1,-1),
    "d332_parsed_slot_null": ("UNKNOWN","completeness","stream_identity",3,-1,1),
    "d332_parsed_slot_key_absent": ("UNKNOWN","completeness","stream_identity",3,-1,0),
    "d332_parsed_ownergen_missing": ("UNKNOWN","completeness","stream_identity",3,-1,4),
    "d332_parsed_ownergen_null": ("UNKNOWN","completeness","stream_identity",3,-1,5),
    "d332_parsed_slot_overflow_u32": ("UNKNOWN","completeness","stream_identity",3,-1,2),
    "d332_parsed_slot_overflow_u64": ("UNKNOWN","completeness","stream_identity",3,-1,2),
    "d332_parsed_ownergen_overflow": ("UNKNOWN","completeness","stream_identity",3,-1,6),
    "d332_parsed_slot_out_of_range": ("UNKNOWN","completeness","stream_identity",3,-1,3),
    "d332_parsed_slot_huge_range": ("UNKNOWN","completeness","stream_identity",3,-1,3),
    "d332_parsed_dup_slot_id": ("UNKNOWN","completeness","stream_identity",3,-1,7),
    "d332_parsed_dup_owner_gen": ("UNKNOWN","completeness","stream_identity",3,-1,8),
    "d332_parsed_order_change": ("MISMATCH","completeness","stream_identity",3,-1,0),
    "d332_parsed_stop_invalid": ("UNKNOWN","completeness","stream_slots",3,-1,5),
    "d332_parsed_outcome_invalid": ("UNKNOWN","completeness","stream_incomplete",3,-1,0),
    "d332_delivery_null_mix": ("UNKNOWN","delivery","delivery_census_missing",3,-1,0),
    "d332_delivery_overflow": ("UNKNOWN","delivery","delivery_census_missing",3,-1,0),
    "d332_dual_null_not_equal": ("UNKNOWN","completeness","stream_identity",5,-1,1),
    "d332_dual_dup_slot_not_equal": ("UNKNOWN","completeness","stream_identity",6,-1,7),
    "d332_dual_dup_owner_not_equal": ("UNKNOWN","completeness","stream_identity",6,-1,8),
    "d332_empty_decisions_zero_rows_equal": ("EQUAL","none","-",-1,-1,-1),
    "d332_empty_decisions_missing_one_side": ("UNKNOWN","completeness","frame_decisions",0,-1,0),
    "d332_empty_slots_key_missing_zero_rows": ("UNKNOWN","completeness","frame_slots",0,-1,0),
    "d332_empty_decisions_nonempty_rows": ("UNKNOWN","completeness","frame_decisions",1,-1,0),
    "d332_one_row_empty_slots": ("UNKNOWN","completeness","stream_slots",0,-1,4),
    "d332_parsed_ordinal_equal": ("EQUAL","none","-",-1,-1,-1),
    "d332_parsed_ordinal_mutation": ("MISMATCH","history_state","frame_ordinal",0,-1,0),
    "d332_parsed_ordinal_overflow": ("UNKNOWN","history_state","frame_ordinal",0,-1,0),
    "d332_parsed_ordinal_pl_null": ("UNKNOWN","history_state","frame_ordinal",0,-1,2),
    "d332_ordinal_o_mutation": ("MISMATCH","history_state","frame_ordinal",0,-1,0),
    "d332_ordinal_ems_mutation": ("MISMATCH","history_state","frame_ordinal",5,-1,1),
    "d332_ordinal_pl_mutation": ("MISMATCH","history_state","frame_ordinal",71,-1,2),
    "d332_ordinal_earliest_row": ("MISMATCH","history_state","frame_ordinal",3,-1,0),
    "d332_ordinal_missing_one_side": ("UNKNOWN","history_state","frame_ordinal",0,-1,2),
    "d332_ordinal_missing_both": ("UNKNOWN","history_state","frame_ordinal",0,-1,0),
    "d332_ordinal_overflow": ("UNKNOWN","history_state","frame_ordinal",0,-1,1),
    "d332_history_row0_before_json_row5": ("MISMATCH","history_state","history",0,-1,105),
    "d332_json_row0_before_history_row5": ("MISMATCH","history_state","frame_ordinal",0,-1,0),
    "d332_dup_owner_one_side": ("UNKNOWN","completeness","stream_identity",4,-1,8),
    "d332_dup_owner_both": ("UNKNOWN","completeness","stream_identity",4,-1,8),
    "d332_dup_slot_both": ("UNKNOWN","completeness","stream_identity",7,-1,7),
    "d332_late_cancel_owner_mismatch": ("MISMATCH","completeness","stream_identity",7,-1,1),
    "d332_late_cancel_parsed_equal": ("EQUAL","none","-",-1,-1,-1),
    "d332_late_cancel_vs_plain": ("MISMATCH","delivery","delivery_census",7,-1,4),
    "d332_late_cancel_null_slot": ("UNKNOWN","completeness","stream_identity",7,-1,1),
    "d332_late_cancel_final_state": ("MISMATCH","final_state","final_state",7,-1,2),
    "d332_identity_earliest_index": ("UNKNOWN","completeness","stream_identity",2,-1,3),
    "d332_identity_before_delivery": ("MISMATCH","completeness","stream_identity",2,-1,0),
    "d332_identity_before_final": ("MISMATCH","completeness","stream_identity",0,-1,0),
    "d332_history_before_identity": ("MISMATCH","history_state","history",0,-1,105),
    "d332_logits_before_identity": ("MISMATCH","logits","logits",10,2,43071),
}
ALLOWED_STAGE = {"none","history_state","rank_evidence","logits","selection_draw",
                 "commit_cancel","completeness","delivery","stop_settings","final_state"}
ALLOWED_SUB = {"-"}|{v[2] for v in EXPECT.values()}
ALLOWED_SUB |= {"ordered_inputs","active_mask","epoch","history","request","reuse",
                "reuse_pages","append","ring","observer","sampling_mode","rank_evidence",
                "logits","selection_draw","commit_cancel","frame_missing","frame_truncated",
                "frame_refused","frame_decisions","frame_slots","stream_slots",
                "stream_incomplete","callback_missing","callback_outcomes",
                "delivery_census_missing","delivery_census","stop_settings_missing",
                "stop_settings","final_state_missing","final_state"}

rows = load(OUT / "d332_results.jsonl")
by = {r["case"]: r for r in rows}
ck(len(rows) == len(by), "unique d332 cases")
for r in rows:
    ck(set(r) == KEYS, f"d332 keys {r.get('case')}")
    ck(r["sub"] in ALLOWED_SUB, f"sub {r['case']} {r['sub']}")
    ck(r["stage"] in ALLOWED_STAGE, f"stage {r['case']} {r['stage']}")
    ck(r["verdict"] in ("EQUAL","MISMATCH","UNKNOWN","INFO"), "verdict enum")
for name, exp in EXPECT.items():
    ck(name in by, f"missing d332 {name}")
    if name in by:
        r = by[name]
        got = (r["verdict"],r["stage"],r["sub"],r["ordinal"],r["rank"],r["local"])
        ck(got == exp, f"{name} got {got} want {exp}")
for info in ("d332_sizes","d332_owner_cost","d332_burst72_spread_ns",
             "d332_validate_slots_ns","d332_parse_evidence_ns","d332_total"):
    ck(info in by, f"missing info {info}")

# Sizes and cost.
ck(by["d332_sizes"]["n1"] == 288 and by["d332_sizes"]["n2"] == 52 and
   by["d332_sizes"]["n3"] == 184, "d332 struct sizes preserved")
ck(by["d332_owner_cost"]["n1"] == 16, "SlotOwner 16B")
ck(by["d332_owner_cost"]["n3"] == 8 * 16, "8-slot owner sidecar bytes")
eq = by["d332_burst72_equal"]
ck(eq["words"] == 72 * 129280, "joined equal logits words")
ck(eq["n2"] == 8 * (9 * 409600 + 36), "joined equal history words")
ck(eq["n3"] == 72 * 129280, "joined equal cost logits")
ck(eq["n1"] > 0, "joined equal timing")
sp = by["d332_burst72_spread_ns"]
ck(0 < sp["n1"] <= sp["n2"] <= sp["n3"], f"timing spread {sp}")
ck(by["d332_validate_slots_ns"]["n1"] > 0 and by["d332_validate_slots_ns"]["n2"] == 20001 and
   by["d332_validate_slots_ns"]["n3"] == 8 * (52 + 16), "validate-only cost")
ck(by["d332_parse_evidence_ns"]["n1"] > 0 and by["d332_parse_evidence_ns"]["n2"] > 0 and
   by["d332_parse_evidence_ns"]["n3"] == 8, "parse evidence cost")
ck(by["d332_total"]["n2"] < 450 * 1024, f"d332 peak rss {by['d332_total']['n2']}")
ck(by["d332_total"]["n3"] > 0, "d332 checks")
tm = json.loads((OUT / "timing.json").read_text())
ck(len(tm["base_ns"]) == 4 and len(tm["cand_ns"]) == 3, "timing repeat counts")
ck(all(x > 0 for x in tm["base_ns"] + tm["cand_ns"]), "timing positive")
ck(tm["base_median"] > 0 and tm["cand_median"] > 0, "timing medians")
ck(tm["cand_median"] < tm["base_median"] * 1.25,
   f"candidate equal compare within 25% of baseline ({tm['ratio']})")
ck(len(tm["base_legacy72_ns"]) == 4 and len(tm["cand_legacy72_ns"]) == 3,
   "legacy72 timing repeat counts")
ck(tm["cand_legacy72_median"] < tm["base_legacy72_median"] * 1.25,
   f"legacy72 within 25% ({tm['legacy72_ratio']})")

# Baseline red residuals and candidate fixed residual pins (same names in d324_results).
base = {r["case"]: r for r in load(OUT / "baseline_d324" / "d324_results.jsonl")}
cand = {r["case"]: r for r in load(OUT / "d324_results.jsonl")}
ck(len(base) == len(cand) and set(base) == set(cand), "d324 case sets preserved")
RED_RES = {
    "residual_slot_id_swap": ("EQUAL","none","-",-1,-1,-1),
    "residual_duplicate_slot_id": ("EQUAL","none","-",-1,-1,-1),
    "residual_nonempty_rows_empty_slots": ("EQUAL","none","-",-1,-1,-1),
    "residual_json_ordinal_fields_ignored": ("EQUAL","none","-",-1,-1,-1),
}
FIX_RES = {
    "residual_slot_id_swap": ("MISMATCH","completeness","stream_identity",0,-1,0),
    "residual_duplicate_slot_id": ("UNKNOWN","completeness","stream_identity",7,-1,7),
    "residual_nonempty_rows_empty_slots": ("UNKNOWN","completeness","stream_slots",0,-1,4),
    "residual_json_ordinal_fields_ignored": ("MISMATCH","history_state","frame_ordinal",0,-1,0),
}
def sig(r):
    return (r["verdict"],r["stage"],r["sub"],r["ordinal"],r["rank"],r["local"])
for name, exp in RED_RES.items():
    ck(sig(base[name]) == exp, f"baseline red {name}: {sig(base[name])}")
for name, exp in FIX_RES.items():
    ck(sig(cand[name]) == exp, f"candidate fixed {name}: {sig(cand[name])}")
nreg = 0
for name, b in base.items():
    if name in RED_RES:
        continue
    c = cand[name]
    ck(sig(b) == sig(c) and b["words"] == c["words"], f"d324 green regressed {name}")
    nreg += 1
ck(nreg == len(base) - len(RED_RES), "all non-residual d324 rows green")

# Old suites preserved + stdout gates; candidate D324 summary count unchanged vs baseline.
txt = (OUT / "candidate_stdout.txt").read_text()
btxt = (OUT / "baseline_d324" / "stdout.txt").read_text()
for pat in (r"INTEGRATED cases=23 checks=5950 failed=0",
            r"D307 cases=44 checks=18623 failed=0",
            r"D309 cases=99 checks=18743 failed=0",
            r"D324 cases=\d+ checks=\d+ failed=0",
            r"D332 cases=\d+ checks=\d+ failed=0"):
    ck(re.search(pat, txt) is not None, f"stdout {pat}")
for pat in (r"INTEGRATED cases=23 checks=5950 failed=0",
            r"D307 cases=44 checks=18623 failed=0",
            r"D309 cases=99 checks=18743 failed=0",
            r"D324 cases=\d+ checks=\d+ failed=0"):
    ck(re.search(pat, btxt) is not None, f"baseline_d324 stdout {pat}")
def d324_summary_core(p):
    t = p.read_text()
    m = re.search(r"D324 cases=(\d+) checks=(\d+) failed=(\d+)", t)
    return m.groups() if m else None
ck(d324_summary_core(OUT / "d324_summary.txt") ==
   d324_summary_core(OUT / "baseline_d324" / "d324_summary.txt"),
   "D324 case/check counts unchanged by D332")
err = (W / "logs" / "harness.err").read_text()
ck(err == "", "harness stderr empty")

out = {"checks": checks, "failures": len(fails), "d332_controls": len(EXPECT),
       "d324_preserved": nreg, "red_residuals": len(RED_RES)}
(OUT / "verify_d332.json").write_text(json.dumps(out) + "\n")
print(f"D332 VERIFY checks={checks} failures={len(fails)} controls={len(EXPECT)} "
      f"d324_preserved={nreg} red_residuals={len(RED_RES)}")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)

#!/usr/bin/env python3
"""D324 independent verifier: joined witness controls, residue pins, budgets, hashes."""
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

EXPECT = {
    "d324_burst72_joined_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "d324_hist_flip100_row0": ("MISMATCH", "history_state", "history", 0, -1, 105),
    "d324_hist_flip400000_row36": ("MISMATCH", "history_state", "history", 36, -1, 400005),
    "d324_hist_flip0_row18": ("MISMATCH", "history_state", "history", 18, -1, 5),
    "d324_hist_flip_last_row63": ("MISMATCH", "history_state", "history", 63, -1, 409604),
    "d324_hist_last_appended_row71": ("MISMATCH", "history_state", "history", 71, -1, 409612),
    "d324_hist_earliest_ordinal_10": ("MISMATCH", "history_state", "history", 10, -1, 105),
    "d324_hist_earliest_ordinal_0": ("MISMATCH", "history_state", "history", 0, -1, 105),
    "d324_missing_history_empty": ("UNKNOWN", "history_state", "history", 0, -1, -1),
    "d324_missing_history_one_side": ("UNKNOWN", "history_state", "history", -1, -1, -1),
    "d324_missing_history_row71": ("UNKNOWN", "history_state", "history", 71, -1, -1),
    "d324_extra_history_witness": ("UNKNOWN", "history_state", "history", 72, -1, -1),
    "d324_extra_history_zero_rows": ("UNKNOWN", "history_state", "history", 0, -1, -1),
    "d324_zero_rows_no_history_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "d324_missing_stale_observer": ("UNKNOWN", "history_state", "observer", 10, -1, 2),
    "d324_missing_cancelled_observer": ("UNKNOWN", "history_state", "observer", 10, -1, 2),
    "d324_missing_absent_observer": ("UNKNOWN", "history_state", "observer", 10, -1, 0),
    "d324_missing_source": ("UNKNOWN", "history_state", "observer", 10, -1, 5),
    "d324_history_chain_off": ("UNKNOWN", "history_state", "observer", 5, -1, 4),
    "d324_history_request_id": ("MISMATCH", "history_state", "request", 3, -1, 3),
    "d324_history_short_fetch": ("UNKNOWN", "history_state", "history", 10, -1, 505),
    "d324_state_field_before_history_row0": ("MISMATCH", "history_state", "ordered_inputs", 0, -1, 1),
    "d324_state_row0_history_before_row5_meta": ("MISMATCH", "history_state", "history", 0, -1, 105),
    "d324_multi_history_earliest_stage": ("MISMATCH", "history_state", "history", 36, -1, 400005),
    "d324_multi_history_before_later_meta": ("MISMATCH", "history_state", "history", 36, -1, 400005),
    "d324_multi_earlier_meta_wins": ("MISMATCH", "history_state", "ordered_inputs", 5, -1, 2),
    "d324_multi_logits_before_delivery": ("MISMATCH", "logits", "logits", 10, 2, 43071),
    "d324_delivery_earliest_ordinal": ("MISMATCH", "delivery", "callback_outcomes", 2, -1, 0),
    "d324_delivery_earliest_still_2": ("MISMATCH", "delivery", "callback_outcomes", 2, -1, 0),
    "d324_delivery_before_stop_stage": ("MISMATCH", "delivery", "callback_outcomes", 2, -1, 0),
    "d324_stop_earliest_ordinal_before_final": ("MISMATCH", "stop_settings", "stop_settings", 1, -1, 1),
    "d324_final_earliest_slot": ("MISMATCH", "final_state", "final_state", 2, -1, 1),
    "d324_history_mismatch_before_missing_frame": ("MISMATCH", "history_state", "history", 0, -1, 105),
    "d324_missing_history_before_logits": ("UNKNOWN", "history_state", "history", 0, -1, -1),
    "d324_missing_frame_before_delivery": ("UNKNOWN", "completeness", "frame_missing", 0, -1, 0),
    "d324_joined_len_0_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "d324_joined_len_65535_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "d324_joined_len_65535_flip_first": ("MISMATCH", "history_state", "history", 0, -1, 5),
    "d324_joined_len_65535_flip_last": ("MISMATCH", "history_state", "history", 0, -1, 65539),
    "d324_joined_len_65536_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "d324_joined_len_65536_flip_first": ("MISMATCH", "history_state", "history", 0, -1, 5),
    "d324_joined_len_65536_flip_last": ("MISMATCH", "history_state", "history", 0, -1, 65540),
    "d324_joined_len_65537_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "d324_joined_len_65537_flip_first": ("MISMATCH", "history_state", "history", 0, -1, 5),
    "d324_joined_len_65537_flip_last": ("MISMATCH", "history_state", "history", 0, -1, 65541),
    "d324_joined_len_409600_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "d324_joined_len_409600_flip_first": ("MISMATCH", "history_state", "history", 0, -1, 5),
    "d324_joined_len_409600_flip_last": ("MISMATCH", "history_state", "history", 0, -1, 409604),
    "d324_joined_409600_pos100": ("MISMATCH", "history_state", "history", 0, -1, 105),
    "d324_joined_409600_pos400000": ("MISMATCH", "history_state", "history", 0, -1, 400005),
    "d324_unknown_frame_missing": ("UNKNOWN", "completeness", "frame_missing", 0, -1, 0),
    "d324_unknown_frame_truncated": ("UNKNOWN", "completeness", "frame_truncated", 0, -1, 0),
    "d324_unknown_frame_refused_vs_decisions": ("UNKNOWN", "completeness", "frame_refused", -1, -1, 0),
    "d324_refused_same_marker_not_equal": ("UNKNOWN", "completeness", "frame_refused", -1, -1, 3),
    "d324_refused_marker_difference": ("UNKNOWN", "completeness", "frame_refused", -1, -1, 1),
    "d324_unknown_frame_decisions_missing": ("UNKNOWN", "completeness", "frame_decisions", 0, -1, 0),
    "d324_unknown_frame_slots_missing": ("UNKNOWN", "completeness", "frame_slots", 0, -1, 0),
    "d324_unknown_frame_count_mismatch": ("UNKNOWN", "completeness", "frame_decisions", 1, -1, 0),
    "d324_unknown_slot_missing": ("UNKNOWN", "completeness", "stream_slots", 0, -1, 1),
    "d324_unknown_outcome_missing": ("UNKNOWN", "completeness", "stream_slots", 0, -1, 2),
    "d324_unknown_outcome_failed": ("UNKNOWN", "completeness", "stream_incomplete", 0, -1, 0),
    "d324_unknown_slot_stop_missing": ("UNKNOWN", "completeness", "stream_slots", 0, -1, 3),
    "d324_unknown_callback_missing": ("UNKNOWN", "delivery", "callback_missing", 0, -1, 0),
    "d324_unknown_delivery_missing": ("UNKNOWN", "delivery", "delivery_census_missing", 0, -1, 0),
    "d324_delivery_null_vs_zero": ("MISMATCH", "delivery", "delivery_census", 0, -1, 4),
    "d324_unknown_stop_missing": ("UNKNOWN", "stop_settings", "stop_settings_missing", 0, -1, 0),
    "d324_stop_eos_mismatch": ("MISMATCH", "stop_settings", "stop_settings", 0, -1, 1),
    "d324_unknown_final_missing": ("UNKNOWN", "final_state", "final_state_missing", 0, -1, 0),
    "d324_final_finished_mismatch": ("MISMATCH", "final_state", "final_state", 0, -1, 0),
    "d324_final_emitted_mismatch": ("MISMATCH", "final_state", "final_state", 0, -1, 1),
    "d324_final_outcome_mismatch": ("MISMATCH", "final_state", "final_state", 0, -1, 2),
    "d324_final_stop_mismatch": ("MISMATCH", "final_state", "final_state", 0, -1, 3),
    "d324_history_beats_missing_frame": ("MISMATCH", "history_state", "history", 0, -1, 15),
    "d324_callback_same_count_permutation": ("MISMATCH", "delivery", "callback_outcomes", 2, -1, 0),
    "d324_delivery_census_duplicate": ("MISMATCH", "delivery", "delivery_census", 0, -1, 0),
    "d324_late_final_status": ("MISMATCH", "final_state", "final_state", 7, -1, 0),
    "d324_late_cancelled_outcome": ("MISMATCH", "final_state", "final_state", 7, -1, 2),
    "d324_duplicate_decision_count": ("UNKNOWN", "completeness", "frame_decisions", 72, -1, 0),
    "d324_slot_count_mismatch": ("UNKNOWN", "completeness", "stream_slots", 0, -1, 0),
}
RESIDUAL = {
    "residual_slot_id_swap": ("MISMATCH", "completeness", "stream_identity", 0, -1, 0),
    "residual_duplicate_slot_id": ("UNKNOWN", "completeness", "stream_identity", 7, -1, 7),
    "residual_nonempty_rows_empty_slots": ("UNKNOWN", "completeness", "stream_slots", 0, -1, 4),
    "residual_json_ordinal_fields_ignored": ("MISMATCH", "history_state", "frame_ordinal", 0, -1, 0),
}

def load(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

rows = load(OUT / "d324_results.jsonl")
by = {r["case"]: r for r in rows}
ck(len(rows) == len(by), "unique d324 cases")
keys = {"case","verdict","stage","sub","ordinal","rank","local","words","n1","n2","n3"}
for r in rows:
    ck(set(r) == keys, f"d324 keys {r['case']}")
for name, exp in EXPECT.items():
    ck(name in by, f"missing d324 {name}")
    if name in by:
        r = by[name]
        got = (r["verdict"], r["stage"], r["sub"], r["ordinal"], r["rank"], r["local"])
        ck(got == exp, f"{name} got {got} want {exp}")
for name, exp in RESIDUAL.items():
    ck(name in by, f"missing residual {name}")
    if name in by:
        r = by[name]
        got = (r["verdict"], r["stage"], r["sub"], r["ordinal"], r["rank"], r["local"])
        ck(got == exp, f"{name} got {got} want pinned {exp}")
        ck(r["n1"] > 0, f"{name} cost missing")

eq = by["d324_burst72_joined_equal"]
ck(eq["words"] == 72 * 129280, "joined equal logits words")
ck(eq["n2"] == 8 * (9 * 409600 + 36), "joined equal history words")
ck(eq["n3"] == 72 * 129280, "joined equal cost logits")
ck(eq["n1"] > 0, "joined compare timing")
ck(by["d324_sizes"]["n1"] == 288 and by["d324_sizes"]["n2"] == 52 and
   by["d324_sizes"]["n3"] == 184, "d324 struct sizes")
ck(by["d324_workspace"]["n1"] == 8192, "fixed chunk workspace")
ck(by["d324_total"]["n2"] < 450 * 1024, f"d324 peak rss {by['d324_total']['n2']}")

# D307/D308 44-row candidate + baseline red reproduction.
base = {r["case"]: r for r in load(OUT / "baseline" / "d307_results.jsonl")}
cand = {r["case"]: r for r in load(OUT / "d307_results.jsonl")}
ck(len(base) == 29, f"baseline D307 cases {len(base)}")
ck(len(cand) == 44, f"candidate D307/D308 cases {len(cand)}")
ck(set(base) <= set(cand), "all 29 D307 cases retained")
red = {
    "burst_history_409600_early_flip": ("EQUAL", "none", "-", -1, -1, -1),
    "burst_history_409600_ring_flip_coord": ("MISMATCH", "history_state", "history", 0, -1, 6789),
    "burst_shared_vs_independent_callback": ("EQUAL", "none", "-", -1, -1, -1),
    "burst_eos_param_diff": ("EQUAL", "none", "-", -1, -1, -1),
    "refused_frame_false_equal": ("EQUAL", "none", "-", -1, -1, -1),
}
for name, exp in red.items():
    r = base[name]
    got = (r["verdict"], r["stage"], r["sub"], r["ordinal"], r["rank"], r["local"])
    ck(got == exp, f"baseline red {name} got {got} want {exp}")
fixed = {
    "burst_shared_vs_independent_callback": ("MISMATCH", "delivery", "callback_outcomes", 58, -1, 0),
    "burst_eos_param_diff": ("MISMATCH", "stop_settings", "stop_settings", 0, -1, 1),
    "refused_frame_false_equal": ("UNKNOWN", "completeness", "frame_refused", -1, -1, 3),
}
for name, exp in fixed.items():
    r = cand[name]
    got = (r["verdict"], r["stage"], r["sub"], r["ordinal"], r["rank"], r["local"])
    ck(got == exp, f"candidate fixed {name} got {got} want {exp}")

# Integrated 23, D309 99, summaries and budget.
integ = load(OUT / "integrated.jsonl")
ck(len(integ) == 23, f"integrated rows {len(integ)}")
d309 = {r["case"]: r for r in load(OUT / "d309_results.jsonl")}
ck(len(d309) == 99, f"d309 rows {len(d309)}")
ck(d309["legacy_pos100_false_equal"]["verdict"] == "EQUAL", "legacy history red retained")
ck(d309["orig409600_pos100_same_ring"]["local"] == 105, "d309 pos100 absolute")
ck(d309["orig409600_pos400000"]["local"] == 400005, "d309 pos400000 absolute")
ck(d309["burst72_equal"]["verdict"] == "EQUAL", "d309 burst72 equal")
ck(d309["d309_total"]["n2"] < 450 * 1024, f"d309 peak rss {d309['d309_total']['n2']}")
txt = (OUT / "candidate_stdout.txt").read_text()
for pat in (r"INTEGRATED cases=23 checks=5950 failed=0",
            r"D307 cases=44 checks=18623 failed=0",
            r"D309 cases=99 checks=18743 failed=0",
            r"D324 cases=\d+ checks=\d+ failed=0"):
    ck(re.search(pat, txt) is not None, f"stdout {pat}")
err = (W / "logs" / "harness.err").read_text()
ck(err == "", "harness stderr empty")
checksums = (OUT / "pins.sha256").read_text()
ck("c0b843faca12b3ca72fe140f69602f438b34e037d260726262aa4f55aec16c38" in checksums,
   "d263 pin")
ck("648483dfce174524c435d83e87d3e02c4e688746bd07e02ef8f0df21a9e4855a" in checksums,
   "d263 telemetry pin")
ck("86f194b37fc9275ab0d7fb11b7ddb55ecd2468f26be32755d2d858e0c3f71920" in checksums,
   "d278 pin")

# No raw tokens/scores/seeds/frames in aggregate outputs: only fixed keys + safe strings.
allowed_sub = set(v[2] for v in EXPECT.values()) | set(v[2] for v in RESIDUAL.values()) | {"-", "ordered_inputs", "active_mask",
    "epoch", "history", "request", "reuse", "reuse_pages", "append", "ring", "observer",
    "sampling_mode", "rank_evidence", "logits", "selection_draw", "commit_cancel",
    "frame_missing", "frame_truncated", "frame_refused", "frame_decisions", "frame_slots",
    "stream_slots", "stream_incomplete", "stream_identity", "frame_ordinal",
    "callback_missing", "callback_outcomes",
    "delivery_census_missing", "delivery_census", "stop_settings_missing", "stop_settings",
    "final_state_missing", "final_state"}
for r in rows:
    ck(r["sub"] in allowed_sub, f"sub {r['sub']}")
    ck(r["verdict"] in ("EQUAL", "MISMATCH", "UNKNOWN", "INFO"), "verdict")
    ck(r["stage"] in ("none", "history_state", "rank_evidence", "logits", "selection_draw",
                      "commit_cancel", "completeness", "delivery", "stop_settings",
                      "final_state"), "stage")

out = {"checks": checks, "failures": len(fails), "d324_controls": len(EXPECT),
       "residual_pins": len(RESIDUAL), "d307_baseline": len(base), "d307_candidate": len(cand),
       "d309_cases": len(d309), "integrated_cases": len(integ)}
(OUT / "verify_d324.json").write_text(json.dumps(out) + "\n")
print(f"D324 VERIFY checks={checks} failures={len(fails)} controls={len(EXPECT)} "
      f"residuals={len(RESIDUAL)}")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)

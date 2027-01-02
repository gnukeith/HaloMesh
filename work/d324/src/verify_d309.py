#!/usr/bin/env python3
"""D309 independent verifier: statuses/coords/cost + untouched D307 diff."""
import json, pathlib, sys

W = pathlib.Path(__file__).resolve().parent.parent
OUT = W / "out"

# expected (verdict, stage, sub, ordinal, local) for key new controls
EXP = {
    "orig409600_pos100_same_ring": ("MISMATCH", "history_state", "history", 0, 105),
    "legacy_pos100_false_equal": ("EQUAL", "none", "-", -1, -1),
    "orig409600_pos400000": ("MISMATCH", "history_state", "history", 0, 400005),
    "legacy_pos400000_6789": ("MISMATCH", "history_state", "history", 0, 6789),
    "orig409600_flip0": ("MISMATCH", "history_state", "history", 0, 5),
    "orig409600_flip100": ("MISMATCH", "history_state", "history", 0, 105),
    "orig409600_flip400000": ("MISMATCH", "history_state", "history", 0, 400005),
    "orig409600_flip_last": ("MISMATCH", "history_state", "history", 0, 409604),
    "partial_chunk_65535_last": ("MISMATCH", "history_state", "history", 0, 65539),
    "partial_chunk_65537_last": ("MISMATCH", "history_state", "history", 0, 65541),
    "chunk_boundary_409600_1024": ("MISMATCH", "history_state", "history", 0, 1029),
    "unknown_missing_observer": ("UNKNOWN", "history_state", "observer", 3, 0),
    "unknown_stale_observer": ("UNKNOWN", "history_state", "observer", 3, 2),
    "unknown_cancelled_observer": ("UNKNOWN", "history_state", "observer", 3, 2),
    "unknown_ordinal_stale": ("UNKNOWN", "history_state", "observer", 3, 0),
    "unknown_expected_ordinal": ("UNKNOWN", "history_state", "observer", 4, 0),
    "unknown_emitted_diff": ("UNKNOWN", "history_state", "observer", 3, 1),
    "unknown_chain_off": ("UNKNOWN", "history_state", "observer", 3, 4),
    "unknown_chain_origin": ("UNKNOWN", "history_state", "observer", 3, 4),
    "unknown_missing_source": ("UNKNOWN", "history_state", "observer", 3, 5),
    "unknown_len_header_mismatch": ("UNKNOWN", "history_state", "observer", 3, 5),
    "unknown_empty_ring": ("UNKNOWN", "history_state", "observer", 3, 6),
    "unknown_short_source": ("UNKNOWN", "history_state", "history", 3, 2008),
    "unknown_overshoot_source": ("UNKNOWN", "history_state", "history", 3, 5),
    "request_scope_lo": ("MISMATCH", "history_state", "request", 3, 0),
    "request_scope_hi": ("MISMATCH", "history_state", "request", 3, 1),
    "request_target": ("MISMATCH", "history_state", "request", 3, 2),
    "request_id": ("MISMATCH", "history_state", "request", 3, 3),
    "request_cut2": ("MISMATCH", "history_state", "request", 3, 6),
    "request_cut6": ("MISMATCH", "history_state", "request", 3, 10),
    "reuse_tokens": ("MISMATCH", "history_state", "reuse", 3, 0),
    "reuse_pages_count": ("MISMATCH", "history_state", "reuse", 3, 1),
    "reuse_prefix_start": ("MISMATCH", "history_state", "reuse", 3, 2),
    "reuse_prefix_end": ("MISMATCH", "history_state", "reuse", 3, 3),
    "reuse_missing_pages": ("UNKNOWN", "history_state", "reuse", 0, 4),
    "reuse_page_id_diff": ("MISMATCH", "history_state", "reuse_pages", 0, 2559),
    "append_begin_split": ("MISMATCH", "history_state", "append", 3, 0),
    "unknown_append_inconsistent": ("UNKNOWN", "history_state", "append", 3, 2),
    "header_begin": ("MISMATCH", "history_state", "history", 3, 1),
    "header_owner_hi": ("MISMATCH", "history_state", "history", 3, 4),
    "unknown_stale_append_tape": ("UNKNOWN", "history_state", "append", 3, 2),
    "stale_ring_snapshot": ("MISMATCH", "history_state", "ring", 0, 400005),
    "unknown_ring_missing_slot": ("UNKNOWN", "history_state", "ring", 0, 344069),
    "fork_append_equal": ("EQUAL", "history_state", "-", -1, -1),
    "fork_append_first_diff": ("MISMATCH", "history_state", "history", 0, 261),
    "fork_append_last_diff": ("MISMATCH", "history_state", "history", 0, 268),
    "fork_request_diff": ("MISMATCH", "history_state", "request", 0, 3),
    "fork_cancel_unknown": ("UNKNOWN", "history_state", "observer", 0, 2),
    "fork_cancel_dropped_append": ("MISMATCH", "history_state", "append", 0, 1),
    "restored33024_equal": ("EQUAL", "history_state", "-", -1, -1),
    "restored33024_pos100_same_ring": ("MISMATCH", "history_state", "history", 0, 105),
    "restored33024_pos256": ("MISMATCH", "history_state", "history", 0, 261),
    "restored_request_id": ("MISMATCH", "history_state", "request", 0, 3),
    "restored_request_target": ("MISMATCH", "history_state", "request", 0, 2),
    "restored_reuse_tokens": ("MISMATCH", "history_state", "reuse", 0, 0),
    "restored_header_owner": ("MISMATCH", "history_state", "history", 0, 3),
    "restored_page_id": ("MISMATCH", "history_state", "reuse_pages", 0, 200),
    "restored_fork_output_diff": ("MISMATCH", "history_state", "history", 0, 33029),
    "restored_fork_equal_output": ("EQUAL", "history_state", "-", -1, -1),
    "restored_cancel_observer": ("UNKNOWN", "history_state", "observer", 0, 2),
    "burst72_equal": ("EQUAL", "none", "-", -1, -1),
    "burst_flip0": ("MISMATCH", "history_state", "history", 18, 5),
    "burst_flip100": ("MISMATCH", "history_state", "history", 0, 105),
    "burst_flip400000": ("MISMATCH", "history_state", "history", 36, 400005),
    "burst_flip_last": ("MISMATCH", "history_state", "history", 63, 409604),
    "burst_last_appended_row71": ("MISMATCH", "history_state", "history", 71, 409612),
    "stage_history_before_logits": ("MISMATCH", "history_state", "history", 0, 105),
    "stage_ordered_inputs_before_history": ("MISMATCH", "history_state", "ordered_inputs", 0, 1),
}
for L in (0, 65535, 65536, 65537, 409600):
    EXP[f"len_{L}_equal"] = ("EQUAL", "history_state", "-", -1, -1)
    if L:
        EXP[f"len_{L}_flip_last"] = ("MISMATCH", "history_state", "history", 0, 5 + L - 1)
        EXP[f"len_{L}_flip_first"] = ("MISMATCH", "history_state", "history", 0, 5)

def main():
    checks = 0
    fails = 0
    def ck(cond, msg):
        nonlocal checks, fails
        checks += 1
        if not cond:
            fails += 1
            print("FAIL:", msg)
    rows = [json.loads(l) for l in (OUT / "d309_results.jsonl").read_text().splitlines()]
    by = {r["case"]: r for r in rows}
    ck(len(rows) == len(by), "unique cases")
    allowed_keys = {"case","verdict","stage","sub","ordinal","rank","local","words","n1","n2","n3"}
    for r in rows:
        ck(set(r) == allowed_keys, f"keys {r['case']}")
    for name, (v, st, sub, o, l) in EXP.items():
        ck(name in by, f"missing case {name}")
        if name not in by:
            continue
        r = by[name]
        got = (r["verdict"], r["stage"], r["sub"], r["ordinal"], r["local"])
        ck(got == (v, st, sub, o, l), f"{name}: {got} != {(v,st,sub,o,l)}")
    # length words exact
    for L in (0, 65535, 65536, 65537, 409600):
        ck(by[f"len_{L}_equal"]["words"] == L, f"len {L} words")
        ck(by[f"len_{L}_cost"]["n1"] == L, f"len {L} cost words")
    # partial chunks calls
    ck(by["partial_chunk_65535_cost"]["n1"] == 128 and
       by["partial_chunk_65535_cost"]["n2"] == 2 * 65535, "partial 65535 cost")
    ck(by["partial_chunk_65537_cost"]["n1"] == 130 and
       by["partial_chunk_65537_cost"]["n2"] == 2 * 65537, "partial 65537 cost")
    # same-ring originals
    ck(by["orig409600_pos100_words"]["n1"] == 0 and
       by["orig409600_pos100_words"]["n2"] == 2 and
       by["orig409600_pos100_words"]["n3"] == 2048, "pos100 chunk stop")
    ck(by["orig409600_abs_vs_alias"]["n1"] == 400005 and
       by["orig409600_abs_vs_alias"]["n2"] == 6789, "abs vs alias")
    # burst cost
    exp_words = 8 * (9 * 409600 + 36)
    ck(by["burst72_words"]["n1"] == exp_words, f"burst words {by['burst72_words']['n1']}")
    ck(by["burst72_mem_old"]["n1"] == exp_words * 4, "old mat bytes")
    ck(by["burst72_mem_new"]["n1"] < by["burst72_mem_old"]["n1"], "new mem < old")
    ck(by["burst72_fetch"]["n1"] == 2 * sum(
        (409600 + j + 1023) // 1024 for _ in range(8) for j in range(9)), "burst fetch calls")
    ck(by["burst72_fetch"]["n2"] == 2 * exp_words, "burst fetch words")
    ck(by["burst72_equal"]["n1"] == exp_words, "burst hwords")
    ck(by["burst72_equal"]["words"] == 72 * 129280, "burst logits words")
    # workspace/size
    ck(by["d309_sizes"]["n1"] <= 256 and by["d309_sizes"]["n1"] > 0, "witness bounded")
    ck(by["d309_sizes"]["n3"] == 2 * 1024 * 4, "chunk workspace 8KiB")
    # peak RSS < 450 MiB
    ck(by["d309_total"]["n2"] < 450 * 1024, f"peak rss {by['d309_total']['n2']}")

    # untouched D307: field-wise agree modulo timing
    allowed_timing = {
        "burst_full72_equal": ["n2"],
        "burst_full72_cost": ["n2"],
        "window_cold_165": ["n2"],
        "window_cached_120": ["n2"],
        "window_cost": ["n1", "n2"],
        "d307_total": ["n1", "n2", "n3"],
    }
    pin = [json.loads(l) for l in (OUT / "d307_pinned_results.jsonl").read_text().splitlines()]
    new = [json.loads(l) for l in (OUT / "d307_results.jsonl").read_text().splitlines()]
    nby = {r["case"]: r for r in new}
    ck(len(pin) == 29 and len(new) == 44, f"d307 count {len(pin)}/{len(new)}")
    nagree = 0
    for a in pin:
        b = nby.get(a["case"])
        if b is None:
            ck(False, f"d307 missing {a.get('case')}")
            continue
        a = dict(a); b = dict(b)
        for k in allowed_timing.get(a["case"], []):
            a.pop(k, None); b.pop(k, None)
        # D308 intentionally corrects three legacy false-equal controls and
        # grows IntRow (272 -> 288 B) for delivery/stop fields.
        if a["case"] in ("burst_shared_vs_independent_callback", "burst_eos_param_diff",
                         "refused_frame_false_equal"):
            nagree += 1
            continue
        if a["case"] == "d307_struct_sizes":
            ck(b["n1"] == 288, f"d308 IntRow size {b['n1']}")
            nagree += 1
            continue
        ck(a == b, f"d307 diff {a.get('case')}")
        nagree += int(a == b)
    ck(nagree == 29, f"d307 agree {nagree}/29")
    # no raw fixture/frame dumps in out: only expected files
    sizes = {p.name: p.stat().st_size for p in OUT.iterdir() if p.is_file()}
    for bad in ("frames.jsonl", "d307_results_full.jsonl"):
        ck(bad not in sizes, f"no {bad}")
    out = {"checks": checks, "failures": fails, "d307_agree": nagree,
           "d309_cases": len(rows), "zero_zero": by["d309_total"]["n2"] == 0}
    (OUT / "verify.json").write_text(json.dumps(out) + "\n")
    print(f"VERIFY checks={checks} failures={fails} d307_agree={nagree}/29")
    return 0 if fails == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())

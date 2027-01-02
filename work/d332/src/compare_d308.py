#!/usr/bin/env python3
"""D308 additive comparison: baseline D307 (29) vs candidate (44) + integrated 23."""
import json
import pathlib
import re
import sys

base_dir, cand_dir, ref_dir, out_dir = [pathlib.Path(p) for p in sys.argv[1:5]]
out_dir.mkdir(parents=True, exist_ok=True)

TIMING = {
    "burst_full72_equal": {"n2"},
    "burst_full72_cost": {"n2"},
    "window_cold_165": {"n2"},
    "window_cached_120": {"n2"},
    "window_cost": {"n1", "n2"},
    "d307_total": {"n1", "n2", "n3"},
}

def rows(p):
    rs = [json.loads(x) for x in p.read_text().splitlines()]
    assert len(rs) == len({r["case"] for r in rs}), f"duplicate case in {p}"
    return {r["case"]: r for r in rs}

ref = rows(ref_dir / "out" / "d307_results.jsonl")
base = rows(base_dir / "d307_results.jsonl")
cand = rows(cand_dir / "d307_results.jsonl")
assert len(ref) == 29 and len(base) == 29
for name, r in ref.items():
    b = base[name]
    for k in r:
        if k not in TIMING.get(name, set()):
            assert r[k] == b[k], f"baseline mismatch {name}.{k}: {r[k]} != {b[k]}"

expected_changed = {
    "burst_shared_vs_independent_callback": ("MISMATCH", "delivery", "callback_outcomes", 58, -1, 0),
    "burst_eos_param_diff": ("MISMATCH", "stop_settings", "stop_settings", 0, -1, 1),
    "refused_frame_false_equal": ("UNKNOWN", "completeness", "frame_refused", -1, -1, 3),
}
expected_new = {
    "d308_missing_frame": ("UNKNOWN", "completeness", "frame_missing", 0, -1, 0),
    "d308_missing_callback": ("UNKNOWN", "delivery", "callback_missing", 0, -1, 0),
    "d308_missing_stop": ("UNKNOWN", "stop_settings", "stop_settings_missing", 0, -1, 0),
    "d308_missing_vs_zero_stop": ("UNKNOWN", "stop_settings", "stop_settings_missing", 0, -1, 0),
    "d308_missing_final": ("UNKNOWN", "final_state", "final_state_missing", 0, -1, 0),
    "d308_same_count_permutation": ("MISMATCH", "delivery", "callback_outcomes", 0, -1, 0),
    "d308_shared_instances": ("EQUAL", "none", "-", -1, -1, -1),
    "d308_shared_instance_census": ("MISMATCH", "delivery", "delivery_census", 0, -1, 0),
    "d308_eos_after_refusal_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "d308_eos_after_refusal": ("MISMATCH", "delivery", "callback_outcomes", 33, -1, 0),
    "d308_empty_vs_zero": ("UNKNOWN", "completeness", "frame_missing", 0, -1, 0),
    "d308_zero_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "d308_truncated_frame": ("UNKNOWN", "completeness", "frame_truncated", 0, -1, 0),
    "d308_refused_vs_zero": ("UNKNOWN", "completeness", "frame_refused", -1, -1, 0),
    "d308_refused_vs_missing": ("UNKNOWN", "completeness", "frame_missing", 0, -1, 0),
}
assert len(cand) == 29 + len(expected_new) == 44, len(cand)
assert set(expected_new).issubset(cand)
assert set(cand) == set(base) | set(expected_new)

def sig(r):
    return (r["verdict"], r["stage"], r["sub"], r["ordinal"], r["rank"], r["local"])

for name, exp in expected_changed.items():
    assert sig(cand[name]) == exp, f"changed control {name}: {sig(cand[name])} != {exp}"
for name, exp in expected_new.items():
    assert sig(cand[name]) == exp, f"new control {name}: {sig(cand[name])} != {exp}"

for name, b in base.items():
    c = cand[name]
    if name in expected_changed:
        continue
    if name == "d307_struct_sizes":
        assert b["n1"] == 272 and c["n1"] == 288, (b["n1"], c["n1"])
        continue
    for k in b:
        if k in TIMING.get(name, set()):
            continue
        assert b[k] == c[k], f"regression {name}.{k}: {b[k]} -> {c[k]}"
# D309 history controls stay untouched.
assert cand["burst_history_409600_early_flip"]["verdict"] == "EQUAL"
assert sig(cand["burst_history_409600_ring_flip_coord"]) == sig(base["burst_history_409600_ring_flip_coord"])
assert sig(cand["burst_history_tokens_len_truncated"]) == sig(base["burst_history_tokens_len_truncated"])

base_int = (base_dir / "integrated.jsonl").read_text()
cand_int = (cand_dir / "integrated.jsonl").read_text()
assert base_int == cand_int
assert len(base_int.splitlines()) == 23
assert len({json.loads(x)["case"] for x in base_int.splitlines()}) == 23

def parse_run(p):
    text = p.read_text()
    m1 = re.search(r"INTEGRATED cases=(\d+) checks=(\d+) failed=(\d+) bench_ns=(\d+)/(\d+)/(\d+)", text)
    m2 = re.search(r"D307 cases=(\d+) checks=(\d+) failed=(\d+) elapsed_ns=(\d+) peak_rss_kib=(\d+)", text)
    assert m1 and m2, f"counts missing in {p}"
    return {
        "integrated": dict(cases=int(m1[1]), checks=int(m1[2]), failed=int(m1[3]),
                           bench=(int(m1[4]), int(m1[5]), int(m1[6]))),
        "d307": dict(cases=int(m2[1]), checks=int(m2[2]), failed=int(m2[3]),
                     elapsed_ns=int(m2[4]), peak_rss_kib=int(m2[5])),
    }

bs = parse_run(base_dir / "stdout.txt")
cs = parse_run(cand_dir / "stdout.txt")
assert bs["integrated"] == dict(cases=23, checks=5950, failed=0, bench=bs["integrated"]["bench"])
assert cs["integrated"] == dict(cases=23, checks=5950, failed=0, bench=cs["integrated"]["bench"])
assert bs["d307"]["cases"] == 29 and bs["d307"]["checks"] == 13350 and bs["d307"]["failed"] == 0
assert cs["d307"]["cases"] == 44 and cs["d307"]["failed"] == 0
assert cand["d307_total"]["n3"] == cs["d307"]["checks"]
assert base["d307_total"]["n3"] == bs["d307"]["checks"]

def summary_val(p, key):
    t = p.read_text()
    m = re.search(rf"{key}=([0-9.]+)", t)
    assert m, f"{key} missing in {p}"
    return m[1]

b_full = base["burst_full72_equal"]["n2"]
c_full = cand["burst_full72_equal"]["n2"]
lines = [
    "D308 COMPARE PASS",
    f"baseline integrated cases={bs['integrated']['cases']} checks={bs['integrated']['checks']} failed={bs['integrated']['failed']}",
    f"baseline d307 cases={bs['d307']['cases']} checks={bs['d307']['checks']} failed={bs['d307']['failed']} elapsed_ns={bs['d307']['elapsed_ns']} peak_rss_kib={bs['d307']['peak_rss_kib']}",
    f"candidate integrated cases={cs['integrated']['cases']} checks={cs['integrated']['checks']} failed={cs['integrated']['failed']}",
    f"candidate d307 cases={cs['d307']['cases']} checks={cs['d307']['checks']} failed={cs['d307']['failed']} elapsed_ns={cs['d307']['elapsed_ns']} peak_rss_kib={cs['d307']['peak_rss_kib']}",
    f"delta_cases={cs['d307']['cases'] - bs['d307']['cases']} delta_checks={cs['d307']['checks'] - bs['d307']['checks']}",
    f"sizeof_IntRow baseline={base['d307_struct_sizes']['n1']} candidate={cand['d307_struct_sizes']['n1']}",
    f"wrapper_row_bytes baseline={summary_val(base_dir / 'integrated_summary.txt', 'wrapper_row_bytes')} candidate={summary_val(cand_dir / 'integrated_summary.txt', 'wrapper_row_bytes')}",
    f"full72_compare_ns baseline={b_full} candidate={c_full} ratio={c_full / b_full:.4f}",
    f"known_differences_marked: delivery(shared_vs_independent)={sig(cand['burst_shared_vs_independent_callback'])} stop_settings(eos_param)={sig(cand['burst_eos_param_diff'])} refused_marker={sig(cand['refused_frame_false_equal'])}",
    f"history_controls_unchanged: early_flip={cand['burst_history_409600_early_flip']['verdict']} ring_flip={sig(cand['burst_history_409600_ring_flip_coord'])} truncated={sig(cand['burst_history_tokens_len_truncated'])}",
]
out = "\n".join(lines) + "\n"
(out_dir / "compare_summary.txt").write_text(out)
print(out, end="")

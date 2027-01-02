#!/usr/bin/env python3
"""Independent verifier for D289 outputs: schema, expectations, hygiene, cost."""
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

# (verdict, stage, ordinal, rank, local)
N = None
EXPECTED = {
    "same_arm_one_row": ("EQUAL", N, N, N, N),
    "same_arm_mixed_mode_four_rows": ("EQUAL", N, N, N, N),
    "empty_rows_both": ("EQUAL", N, N, N, N),
    "empty_active_mask_row": ("EQUAL", N, N, N, N),
    "all_zero_row_equal": ("EQUAL", N, N, N, N),
    "legit_signed_zero_equal": ("EQUAL", N, N, N, N),
    "bf16_edge_nan_equal": ("EQUAL", N, N, N, N),
    "padding_rank2_mutated_ignored": ("EQUAL", N, N, N, N),
    "mutation_only_last_shard": ("MISMATCH", "logits", 1, 2, 43071),
    "d241_ordinal37_non_top_change": ("MISMATCH", "logits", 37, 0, 17),
    "mutation_chunk_boundary": ("MISMATCH", "logits", 0, 1, 1024),
    "signed_zero_bit_mismatch": ("MISMATCH", "logits", 0, 0, 3),
    "nan_bit_mismatch": ("MISMATCH", "logits", 0, 0, 5),
    "ordered_input_abs_pos_diff": ("MISMATCH", "ordered_inputs", 0, N, 1),
    "ordered_input_order_swap": ("MISMATCH", "ordered_inputs", 0, N, 0),
    "active_mask_diff": ("MISMATCH", "active_mask", 1, N, 0),
    "epoch_step_diff": ("MISMATCH", "epoch", 0, N, 0),
    "epoch_kv_generation_diff": ("MISMATCH", "epoch", 0, N, 1),
    "epoch_prefix_end_diff": ("MISMATCH", "epoch", 0, N, 4),
    "history_state_diff": ("MISMATCH", "history", 0, N, 0),
    "history_word_diff": ("MISMATCH", "history", 0, N, 8),
    "sampling_mode_changed": ("MISMATCH", "sampling_mode", 1, N, 0),
    "stage_priority_inputs_before_logits": ("MISMATCH", "ordered_inputs", 0, N, 1),
    "missing_nonwinning_logit": ("UNKNOWN", "logits", 0, 1, 7),
    "missing_last_valid_rank2_word": ("UNKNOWN", "logits", 0, 2, 43071),
    "missing_peer_rank2": ("UNKNOWN", "rank_evidence", 0, 2, 0),
    "missing_peer_arm_a_rank1": ("UNKNOWN", "rank_evidence", 0, 1, 0),
    "wrong_shard_split": ("UNKNOWN", "rank_evidence", 0, 1, 0),
    "missing_row": ("UNKNOWN", "ordered_inputs", 1, N, N),
    "tail_only_history_incomplete": ("UNKNOWN", "history", 0, N, 13),
    "empty_vs_nonempty_rows": ("UNKNOWN", "ordered_inputs", 0, N, N),
    "empty_rows_epoch_diff": ("MISMATCH", "epoch", 0, N, 0),
    "bench_1_rows": ("EQUAL", N, N, N, N),
    "bench_2_rows": ("EQUAL", N, N, N, N),
    "bench_8_rows": ("EQUAL", N, N, N, N),
    "bench_128_rows": ("EQUAL", N, N, N, N),
}
STAGES = {"ordered_inputs", "active_mask", "epoch", "history",
          "sampling_mode", "rank_evidence", "logits"}
FORBIDDEN = ["token", "seed", "score", "vector"]
ALLOWED_ROW_KEYS = {"case", "verdict", "stage", "ordinal", "rank", "local"}
ALLOWED_BENCH_KEYS = {
    "rows", "words_compared", "bytes_compared_two_arms", "fixed_comparator_bytes",
    "observation_meta_bytes", "validate_ns", "validate_min_ns", "validate_median_ns",
    "validate_max_ns", "validate_ns_per_row", "validate_ns_per_word", "fetch_only_ns",
    "fetch_only_min_ns", "fetch_only_median_ns", "fetch_only_max_ns",
    "fetch_only_ns_per_row", "compare_delta_median_ns",
}

checks = 0
failures = 0


def check(cond, msg):
    global checks, failures
    checks += 1
    if not cond:
        failures += 1
        print(f"VERIFY FAIL: {msg}", file=sys.stderr)


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    # 1. results.jsonl schema + expectations + hygiene
    raw_results = (OUT / "results.jsonl").read_text()
    rows = []
    for line in raw_results.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rows.append(obj)
    got_cases = [r["case"] for r in rows]
    check(len(got_cases) == len(set(got_cases)), "unique case names")
    check(set(got_cases) == set(EXPECTED), "exact case set")
    check(len(rows) == len(EXPECTED), "expected case count")
    for r in rows:
        check(set(r.keys()) == ALLOWED_ROW_KEYS, f"allowed keys {r.get('case')}")
        exp = EXPECTED.get(r["case"])
        if exp is None:
            continue
        got = (r["verdict"], r["stage"], r["ordinal"], r["rank"], r["local"])
        check(got == exp, f"expectation {r['case']}")
        if r["verdict"] == "EQUAL":
            check(r["stage"] is None and r["ordinal"] is None and
                  r["rank"] is None and r["local"] is None, f"EQUAL nulls {r['case']}")
        else:
            check(r["stage"] in STAGES, f"stage vocabulary {r['case']}")
            for key in ("ordinal", "rank", "local"):
                val = r[key]
                check(val is None or (isinstance(val, int) and val >= 0),
                      f"coordinate type {r['case']}.{key}")

    # 2. summary.txt
    summary = (OUT / "summary.txt").read_text()
    lines = [x for x in summary.splitlines() if x.strip()]
    check(len(lines) == len(EXPECTED) + 1, "summary line count")
    m = re.search(r"checks=(\d+) failures=(\d+) cases=(\d+) split=(\S+) "
                  r"stride_padding_rank2=(\d+) chunk_words=(\d+) "
                  r"fixed_workspace_bytes=(\d+)", lines[-1])
    check(m is not None, "summary trailer format")
    if m:
        check(int(m.group(2)) == 0, "summary zero failures")
        check(int(m.group(1)) > 0, "summary checks > 0")
        check(int(m.group(3)) == len(EXPECTED), "summary case count")
        check(m.group(4) == "43104/43104/43072", "summary source split")
        check(int(m.group(5)) == 32, "summary stride padding")
        check(int(m.group(6)) == 1024, "summary chunk words")
        check(int(m.group(7)) == 8192, "summary fixed workspace")

    # 3. benchmark.json
    bench_raw = (OUT / "benchmark.json").read_text()
    bench = json.loads(bench_raw)
    check(bench.get("repeats") == 5, "bench repeats")
    check(bench.get("source_split") == [43104, 43104, 43072], "bench source split")
    check(bench.get("stride_padding_rank2") == 32, "bench stride padding")
    check(bench.get("chunk_words") == 1024, "bench chunk words")
    check(bench.get("fixed_workspace_bytes") == 8192, "bench fixed workspace")
    entries = bench.get("entries", [])
    check([e.get("rows") for e in entries] == [1, 2, 8, 128], "bench row sets")
    fixed_vals = set()
    meta_vals = {}
    for e in entries:
        rows_e = e["rows"]
        check(set(e.keys()) == ALLOWED_BENCH_KEYS, f"bench keys rows={rows_e}")
        words = rows_e * 129280
        check(e["words_compared"] == words, f"bench words rows={rows_e}")
        check(e["bytes_compared_two_arms"] == words * 8, f"bench bytes rows={rows_e}")
        fixed_vals.add(e["fixed_comparator_bytes"])
        check(8192 < e["fixed_comparator_bytes"] <= 16384,
              f"bench bounded fixed bytes rows={rows_e}")
        meta_vals[rows_e] = e["observation_meta_bytes"]
        check(e["observation_meta_bytes"] > 0, f"bench meta positive rows={rows_e}")
        for base in ("validate", "fetch_only"):
            arr = e[f"{base}_ns"]
            check(isinstance(arr, list) and len(arr) == 5 and
                  all(isinstance(x, int) and x > 0 for x in arr),
                  f"bench {base} times rows={rows_e}")
            s = sorted(arr)
            check(e[f"{base}_min_ns"] == s[0], f"bench {base} min rows={rows_e}")
            check(e[f"{base}_median_ns"] == s[2], f"bench {base} median rows={rows_e}")
            check(e[f"{base}_max_ns"] == s[4], f"bench {base} max rows={rows_e}")
        check(abs(e["validate_ns_per_row"] - e["validate_median_ns"] / rows_e) < 0.02,
              f"bench per-row rows={rows_e}")
        check(abs(e["validate_ns_per_word"] - e["validate_median_ns"] / words) < 0.001,
              f"bench per-word rows={rows_e}")
        check(abs(e["fetch_only_ns_per_row"] - e["fetch_only_median_ns"] / rows_e) < 0.02,
              f"bench fetch per-row rows={rows_e}")
        check(e["compare_delta_median_ns"] ==
              e["validate_median_ns"] - e["fetch_only_median_ns"],
              f"bench delta rows={rows_e}")
    check(len(fixed_vals) == 1, "fixed comparator bytes invariant across rows")
    check(meta_vals[1] < meta_vals[2] < meta_vals[8] < meta_vals[128],
          "observation metadata grows with rows")
    check(meta_vals[128] - meta_vals[1] < 128 * 128, "bounded observation metadata")

    # 4. hygiene: no token ID, score, seed or vector contents in result outputs
    for name, text in (("results.jsonl", raw_results), ("summary.txt", summary),
                       ("benchmark.json", bench_raw)):
        low = text.lower()
        for bad in FORBIDDEN:
            check(bad not in low, f"forbidden term {bad} in {name}")

    # 5. timing / RSS
    time_txt = (OUT / "time.txt").read_text()
    rss_m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", time_txt)
    check(rss_m is not None, "time.txt peak RSS present")
    peak_rss = int(rss_m.group(1)) if rss_m else -1
    check(0 < peak_rss <= 450 * 1024, "peak RSS within 450 MiB")
    check("Exit status: 0" in time_txt, "time.txt exit status 0")

    # 6. binding + input hashes
    binding = json.loads((OUT / "binding.json").read_text())
    check(binding.get("v_pins_match") is True, "V pins match")
    check(len(binding.get("manifests_verified", [])) == 6, "six manifests bound")
    anchors = binding.get("anchors", [])
    check(len(anchors) >= 20 and all(a.get("matched") is True for a in anchors),
          "source anchors matched")
    named = binding.get("named_v_sources", [])
    check(named == ["V/runtime/src/forward.cpp", "V/runtime/src/spec.cpp",
                    "V/runtime/src/collectives.cpp"], "named V sources")
    input_lines = [x for x in (OUT / "inputs.sha256").read_text().splitlines() if x.strip()]
    check(len(input_lines) == binding.get("input_count"), "inputs count")
    for line in input_lines:
        digest, path = line.split("  ", 1)
        p = pathlib.Path(path)
        check(p.is_file() and sha_file(p) == digest, f"input hash {p.name}")

    # 7. output verify.json
    summary_obj = {
        "checks_passed": checks - failures,
        "failures": failures,
        "cases": len(rows),
        "benchmark_rows": [1, 2, 8, 128],
        "peak_rss_kb": peak_rss,
        "fixed_comparator_bytes": sorted(fixed_vals)[0] if fixed_vals else None,
        "bounded_workspace": True,
    }
    (OUT / "verify.json").write_text(json.dumps(summary_obj, indent=2) + "\n")
    print(f"D289 verify checks={checks} failures={failures} peak_rss_kb={peak_rss}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

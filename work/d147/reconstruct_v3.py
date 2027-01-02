#!/usr/bin/env python3
"""Reconstruct the supplied v3 bench failure: real parity vs harness gating.

Reads the assigned v3 bench log from stdin. Exit 0 only if the log supports:
  * all observed parity counters zero / special error bits 0x0e;
  * every RESULT FAIL line has speed_ok=0;
  * final parity=FAIL is explained by the harness folding speed_ok into
    all_parity_ok, not by an output parity mismatch.
"""

import re
import sys

DIFF_KEYS = [
    "mid_diffs",
    "active_diffs",
    "force_diffs",
    "mask_diffs",
    "v2v3_diffs",
    "uf_v3_diffs",
]
ERR_KEYS = ["err_oracle", "err_v2", "err_v3", "err_unfused"]


def parse_kv(line):
    kv = {}
    for tok in line.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    return kv


def main():
    lines = [ln.rstrip("\n") for ln in sys.stdin if ln.strip()]
    result_lines = [ln for ln in lines if ln.startswith("RESULT ")]
    special_lines = [ln for ln in lines if ln.startswith("SPECIAL ")]
    end_lines = [ln for ln in lines if ln.startswith("SWEEP_END ")]
    failures = []

    if not result_lines:
        failures.append("no RESULT lines")
    if not special_lines:
        failures.append("no SPECIAL lines")
    if len(end_lines) != 1:
        failures.append("expected one SWEEP_END line")

    nonzero_diff_fields = 0
    result_fail = 0
    speed_fail = 0
    speed_gate_mismatch = 0
    alias_mismatch = 0
    saved_mismatch = 0
    zero_err_result = 0
    for ln in result_lines:
        kv = parse_kv(ln)
        for key in DIFF_KEYS:
            if key not in kv:
                failures.append(f"missing {key}")
                continue
            if any(int(x) != 0 for x in kv[key].split("/")):
                nonzero_diff_fields += 1
        if any(int(kv.get(k, "1"), 0) != 0 for k in ERR_KEYS):
            nonzero_diff_fields += 1
        else:
            zero_err_result += 1
        # Verify speed_ok matches its definition.
        v2 = float(kv["v2_ms"])
        v3 = float(kv["v3_ms"])
        speed_ok = int(kv["speed_ok"])
        expected_speed_ok = int(v2 > 0.0 and v3 > 0.0 and v3 < v2)
        if speed_ok != expected_speed_ok:
            speed_gate_mismatch += 1
        if speed_ok == 0:
            speed_fail += 1
        if int(kv.get("speed_ok", "0")) != 1:
            # Harness sets point_ok = parity_ok && speed_ok and prints FAIL
            if kv.get("verdict") != "FAIL":
                speed_gate_mismatch += 1
        if kv.get("fused_ms") != kv.get("v3_ms"):
            alias_mismatch += 1
        uf = float(kv["unfused_ms"])
        fused = float(kv["fused_ms"])
        saved = float(kv["saved_ms"])
        if abs(saved - (uf - fused)) > 0.00015:
            saved_mismatch += 1
        if kv.get("verdict") == "FAIL":
            result_fail += 1

    special_pass = 0
    special_bits_ok = 0
    for ln in special_lines:
        kv = parse_kv(ln)
        for key in DIFF_KEYS:
            if key in kv and any(int(x) != 0 for x in kv[key].split("/")):
                nonzero_diff_fields += 1
        for key in ERR_KEYS:
            if int(kv.get(key, "0"), 0) != 0x0E:
                nonzero_diff_fields += 1
        if int(kv.get("err_bits_ok", "0")) == 1:
            special_bits_ok += 1
        if kv.get("verdict") == "PASS":
            special_pass += 1

    parity_points = None
    parity_label = None
    if end_lines:
        end_kv = parse_kv(end_lines[-1])
        parity_points = int(end_kv.get("parity_points", "-1"))
        parity_label = end_kv.get("parity")

    parsed_points = len(result_lines) + len(special_lines)
    if parity_points != parsed_points:
        failures.append(f"parity_points mismatch {parity_points} != {parsed_points}")
    if parity_label != "FAIL":
        failures.append(f"expected final parity=FAIL, got {parity_label}")
    if nonzero_diff_fields != 0:
        failures.append(f"nonzero observed diffs/errors: {nonzero_diff_fields}")
    if speed_fail == 0:
        failures.append("no speed_ok=0 point; FAIL not explained by speed")
    if result_fail != speed_fail:
        failures.append(
            f"RESULT FAIL count {result_fail} != speed_ok=0 count {speed_fail}"
        )
    if speed_gate_mismatch != 0:
        failures.append(f"speed gate mismatch count {speed_gate_mismatch}")
    if special_bits_ok != len(special_lines):
        failures.append("special err_bits_ok not all 1")
    if special_pass != len(special_lines):
        failures.append("special points not all PASS")
    if alias_mismatch != 0:
        failures.append("fused_ms != v3_ms alias mismatch")
    if saved_mismatch != 0:
        failures.append("saved_ms != unfused_ms - fused_ms outside rounding")

    print(
        f"V3_LOG result_points={len(result_lines)} special_points={len(special_lines)} "
        f"parity_points={parity_points} final_parity={parity_label} "
        f"nonzero_diff_fields={nonzero_diff_fields} "
        f"speed_fail_points={speed_fail} result_fail_lines={result_fail} "
        f"zero_err_result_points={zero_err_result} "
        f"special_bits_ok={special_bits_ok}/{len(special_lines)} "
        f"speed_gate_mismatch={speed_gate_mismatch} "
        f"fused_alias_mismatch={alias_mismatch} saved_mismatch={saved_mismatch}"
    )
    print(
        "V3_CLASSIFICATION real_output_parity_mismatch=0 "
        "harness_failure=speed_folded_into_parity_label"
    )
    if failures:
        for f in failures:
            print(f"CHECK_FAIL {f}")
        print("RESULT FAIL")
        return 1
    print("RESULT PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

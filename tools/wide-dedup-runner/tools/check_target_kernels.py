#!/usr/bin/env python3
"""Fail-closed assertion of expected target kernel ISA rows in a verbose audit_isa.py log."""
import argparse
import re
import sys

ROW_RE = re.compile(r"^(\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (.+)$")
SUM_RE = re.compile(r"^(\S+) gfx1151 wave32, zero spills, scratch and FP64 (\{.*\})$")

EXPECTED = {
    "halo_wide_dedup_runner": {
        "kernels": 417,
        "images": 3,
        "rows": [
            # HALO-28 dedup_wide.hip (9 kernels) - all wave32, 0 spills/scratch.
            ("9 15 0 0 0 0", r"halo28::dedup_wide_reduce\(hm_moe_dedup, unsigned int\*\)"),
            ("18 55 15372 0 0 0", r"halo28::dedup_wide_schedule_and_quant<hm_moe_dedup>"),
            ("133 107 45184 0 0 0", r"halo28::dedup_wide_project<true, false, 64u, hm_moe_dedup>"),
            ("132 97 45184 0 0 0", r"halo28::dedup_wide_project<true, true, 64u, hm_moe_dedup>"),
            ("130 94 9248 0 0 0", r"halo28::dedup_wide_project<false, false, 64u, hm_moe_dedup>"),
            ("130 86 9248 0 0 0", r"halo28::dedup_wide_project<false, true, 64u, hm_moe_dedup>"),
            ("18 57 15372 0 0 0", r"halo28::dedup_wide_schedule_and_quant<halo28::U2<hm_moe_dedup>>"),
            ("140 107 45184 0 0 0", r"halo28::dedup_wide_project<true, false, 64u, halo28::U2<hm_moe_dedup>>"),
            ("127 104 9248 0 0 0", r"halo28::dedup_wide_project<false, false, 64u, halo28::U2<hm_moe_dedup>>"),
            # guard-04 linear.hip m=1 reference + dedup installed reference rows.
            ("167 75 128 0 192 0", r"persistent<false>\(hm_moe, unsigned int\*\)"),
            ("56 26 0 0 0 0", r"gemv<true, false, 32u, false, \(hm::bench::Load\)3>"),
            ("92 30 8192 2 0 0", r"small_gemm<true, 8u, 1u, unsigned short>"),
            ("14 23 524 0 0 0", r"dedup_schedule_and_quant<16u, true, 3u, hm_moe_dedup>"),
            ("14 21 524 0 0 0", r"dedup_schedule<16u, true, hm_moe_dedup>"),
            # guard-04 ops.hip router kernels.
            ("43 22 8192 0 0 0", r"select_routes<false>"),
            ("45 24 8192 0 0 0", r"select_routes<true>"),
        ],
    },
    "ops.o": {
        "kernels": 10,
        "images": 1,
        "rows": [
            ("43 22 8192 0 0 0", r"select_routes<false>"),
            ("45 24 8192 0 0 0", r"select_routes<true>"),
        ],
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--expect-rc", type=int, default=0)
    ap.add_argument("--section", default="halo_wide_dedup_runner")
    args = ap.parse_args()
    text = open(args.log).read()
    errors = []
    m = re.search(r"(?m)^audit_rc=(\d+)\s*$", text)
    if m and int(m.group(1)) != args.expect_rc:
        errors.append(f"audit_rc={m.group(1)} != {args.expect_rc}")
    sections = {}
    cur = None
    for line in text.splitlines():
        if line.strip() == "VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL":
            cur = []
            continue
        sm = SUM_RE.match(line.strip())
        if sm and cur is not None:
            name = sm.group(1).split("/")[-1]
            sections[name] = (cur, sm.group(2))
            cur = None
            continue
        if cur is not None:
            rm = ROW_RE.match(line)
            if rm:
                cur.append((f"{rm.group(1)} {rm.group(2)} {rm.group(3)} {rm.group(4)} "
                            f"{rm.group(5)} {rm.group(6)}", rm.group(7)))
    exp = EXPECTED[args.section]
    if args.section not in sections:
        errors.append(f"missing audit section for {args.section}")
        rows, summary = [], ""
    else:
        rows, summary = sections[args.section]
    for key in ("kernels", "images"):
        km = re.search(rf"'{key}': (\d+)", summary)
        if not km or int(km.group(1)) != exp[key]:
            errors.append(f"{args.section}: {key} expected {exp[key]}, summary {summary}")
    for want_row, pattern in exp["rows"]:
        rx = re.compile(pattern)
        hits = [r for r in rows if rx.search(r[1])]
        if not hits:
            errors.append(f"{args.section}: missing kernel matching {pattern}")
            continue
        for row, kname in hits:
            if row != want_row:
                errors.append(f"{args.section}: {kname}: row '{row}' != expected '{want_row}'")
    if errors:
        print(f"TARGET KERNEL CHECK FAIL ({len(errors)} errors)")
        for e in errors:
            print("  -", e)
        return 1
    print(f"TARGET KERNEL CHECK PASS ({args.section}: {exp['kernels']} kernels, "
          f"{exp['images']} images; {len(exp['rows'])} target rows match)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

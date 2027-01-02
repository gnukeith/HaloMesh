#!/usr/bin/env python3
"""Build + run the fallback-frozen C++20 kit, verify 0 diffs, emit markdown tables."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    subprocess.run(
        ["g++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-o", str(HERE / "bf16_codec"),
         str(HERE / "main.cpp")],
        check=True,
    )
    subprocess.run(
        [str(HERE / "bf16_codec"), "--all", "--json", str(HERE / "results.json")],
        check=True, stdout=open(HERE / "results.txt", "w"),
    )
    j = json.loads((HERE / "results.json").read_text())
    bad = [e for e in j["exhaustive"] if e["auto_diffs"] or e["forced_diffs"]]
    bad += [r for r in j["bench"] if r["diffs"]]
    if bad:
        print("FAIL: non-zero diffs", bad, file=sys.stderr)
        sys.exit(1)
    print("## Exhaustive Tier-0 proof\n")
    print("| test | auto diffs | forced-compressed diffs | forced bits/w |")
    print("|---|---:|---:|---:|")
    for e in j["exhaustive"]:
        fb = f"{e['forced_bits']:.3f}" if e["forced_bits"] else "—"
        print(f"| {e['codec']} | {e['auto_diffs']} | {e['forced_diffs']} | {fb} |")
    print("\n## Distribution benchmark (4M weights, 1024 x 4096 blocks)\n")
    print("| dist | codec | container | bits/w | ratio | raw blocks | zp line-zero % | outliers/escapes | enc ms | dec ms | diffs |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in j["bench"]:
        lz = f"{r['zp_line_zero_frac']*100:.2f}" if r["codec"] == "ZP12+sparse" else "—"
        oe = r["escapes"] if r["codec"] == "ZIP3+HBM3" else (r["outliers"] if r["codec"] == "BF12+CSR" else "—")
        print(
            f"| {r['dist']} | {r['codec']} | {'RAW64' if r['raw_fallback'] else r['codec']} | "
            f"{r['bits_per_weight']:.3f} | {r['bits_per_weight']/16:.4f} | "
            f"{r['raw_blocks']} | {lz} | {oe} | {r['enc_ms']:.1f} | {r['dec_ms']:.1f} | {r['diffs']} |"
        )
    print("\n## Wave32 per-8-weight decode model (M=4 dot2)\n")
    print("| codec | LDG | VALU | LDS | dot2 | est VGPR/lane | divergence | notes |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for m in j["wave32_model"]:
        print(
            f"| {m['codec']} | {m['loads_per_8w']:.0f} | {m['valu_per_8w']:.0f} | "
            f"{m['lds_per_8w']:.0f} | {m['dot2_per_8w_m4']:.0f} | {m['est_vgprs']:.0f} | "
            f"{m['divergence']:.1f} | {m['notes']} |"
        )
    print("\n## Analytical 3x gfx1151 round projection\n")
    print("Assumptions: T_raw=58 ms/round, shared BF16 = 29.85 GB as stated (26.60 dense + 2.95 head = 29.55; +0.30 GB misc), aggregate 636 GB/s, ideal shared floor 46.93 ms, fixed 11.07 ms other. `T_ideal` = 58 - 46.93*(1-r); `T_amdahl` = 11.07 + 46.93*r. NOT measured GPU tok/s.")
    print("\n| codec | dist | bits/w | ratio | T_ideal ms | T_amdahl ms | tok/s @3 accepted | tok/s @4 accepted |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for dn in ("gauss_0.03", "laplace_0.03"):
        for name in ("BF12+CSR", "ZP12+sparse", "ZIP3+HBM3", "DF11-Huff"):
            r = next(x for x in j["bench"] if x["dist"] == dn and x["codec"] == name)
            ratio = r["bits_per_weight"] / 16.0
            t_ideal = 58.0 - (29.85 / 636.0 * 1000.0) * (1 - ratio)
            other = 58.0 - (29.85 / 636.0 * 1000.0)
            t_amd = other + (29.85 / 636.0 * 1000.0) * ratio
            print(
                f"| {name} | {dn} | {r['bits_per_weight']:.3f} | {ratio:.4f} | "
                f"{t_ideal:.2f} | {t_amd:.2f} | {3/(t_amd/1000):.1f} | {4/(t_amd/1000):.1f} |"
            )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Rebuild harness per mutant from exact pinned source, prove each mutant fails."""
import pathlib, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent
PIN = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/q05/candidate")
MUT = ROOT / "mutants"
if MUT.exists(): shutil.rmtree(MUT)
MUT.mkdir()

MUTANTS = {
 "head_per_tile": ("grouped",
   "return first + offset / chain * chain;", "return first + offset;"),
 "cross_expert_chain": ("grouped",
   "while (length < chain && head + length < count && tiles[head + length].id == tiles[head].id)",
   "while (length < chain && head + length < count)"),
 "head_always_first": ("grouped",
   "return first + offset / chain * chain;", "return first;"),
 "prefetch_early": ("linear", [
   ("if (C + 1 == length && z + depth < blocks) fetch_plane(Q, z + depth);",
    "if (z + depth < blocks) fetch_plane(Q, z + depth);"),
   ("if (C + 1 == length && z + depth < blocks) fetch_panel(z + depth);",
    "if (z + depth < blocks) fetch_panel(z + depth);")]),
 "no_chain_barrier": ("linear",
   "if (z || C) sync_lds();", "if (z) sync_lds();"),
 "no_peak_barrier": ("linear",
   "if (C) sync_lds();", "(void)0;"),
 "acc_index0": ("linear", [
   ("grouped_columns2<Shared>(result[C][Q][0], result[C][Q][1]",
    "grouped_columns2<Shared>(result[0][Q][0], result[0][Q][1]"),
   ("grouped_columns2<Shared>(result[C][q][0], result[C][q][1]",
    "grouped_columns2<Shared>(result[0][q][0], result[0][q][1]"),
   ("grouped_dot<Shared>(result[C][q][j],", "grouped_dot<Shared>(result[0][q][j],")]),
 "epilogue_chain0": ("linear",
   "const ExpertTile &tile = chain[C];", "const ExpertTile &tile = chain[0];"),
 "shared_src_drop": ("linear",
   "else if constexpr (!First && Shared)\n            src += 6 * p.m;",
   "else if constexpr (!First && Shared) {}"),
 "jobs_remap_drop": ("linear",
   "if (row < tile.rows) src = p.jobs[src] / 6;",
   "if (row < tile.rows) src = (tile.begin + row) / 6;"),
 "shared_grid_off": ("linear",
   "grouped_tile<First, true, Rows, Layout, Chain>(p, err, blockIdx.y * Chain,",
   "grouped_tile<First, true, Rows, Layout, Chain>(p, err, blockIdx.y,"),
 "head_filter_inv": ("linear",
   "s.tiles[blockIdx.y].head == blockIdx.y", "s.tiles[blockIdx.y].head != blockIdx.y"),
 "chain_stop_early": ("grouped",
   "while (length < chain && head + length < count", "while (length + 1 < chain && head + length < count"),
 "shared_stage_same": ("linear",
   "unsigned at = index + C;\n        chain[C] = Shared ? ExpertTile{p.experts, Rows * at,",
   "unsigned at = index + C;\n        chain[C] = Shared ? ExpertTile{p.experts, Rows * index,"),
}

rows = []
FILTERS = ["m33-E13-rows16-skew", "m65-E48-rows16-skew", "m81-E16-rows32-tails",
           "m257-E25-rows64-skew"]
GOLDEN = ROOT / "golden.txt"
r = subprocess.run(["taskset", "-c", "4", str(ROOT / "test_cand"), "-q", *FILTERS],
                   capture_output=True, text=True, timeout=120,
                   env={**__import__("os").environ, "HM_GOLDEN_OUT": str(GOLDEN)})
if r.returncode:
    print("candidate golden build failed:", r.stderr[:400]); sys.exit(1)
for name, spec in MUTANTS.items():
    d = MUT / name
    hip = d / "hip"
    hip.mkdir(parents=True)
    lin = (PIN / "hip/linear.hip").read_text()
    grp = (PIN / "hip/grouped.hpp").read_text()
    if spec[0] == "linear":
        changes = spec[1] if isinstance(spec[1], list) else [(spec[1], spec[2])]
        for a, b in changes:
            assert a in lin, (name, a)
            lin = lin.replace(a, b)
    else:
        assert spec[1] in grp, (name, spec[1])
        grp = grp.replace(spec[1], spec[2])
    (hip / "linear.hip").write_text(lin)
    (hip / "grouped.hpp").write_text(grp)
    subprocess.run([sys.executable, str(ROOT / "extract.py"), str(d), str(d / "prod.inc")],
                   check=True, stdout=subprocess.DEVNULL)
    exe = d / "test"
    cmd = ["g++", "-std=c++20", "-O1", "-g0", "-ffp-contract=off", "-pthread",
           "-Wno-unknown-pragmas", f"-I{hip}", f"-I{PIN/'hip'}", f"-I{PIN/'include'}",
           f"-I{ROOT}", f'-DPROD_INC="{d/"prod.inc"}"', str(ROOT / "test.cpp"), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        rows.append((name, "BUILD_FAIL", r.stderr[:160].replace("\n", " ")))
        continue
    r = subprocess.run(["taskset", "-c", "4", str(exe), "-q", *FILTERS],
                       capture_output=True, text=True, timeout=120,
                       env={**__import__("os").environ, "HM_GOLDEN": str(GOLDEN)})
    first = next((l for l in r.stderr.splitlines() if "FAIL:" in l), "")
    rows.append((name, "KILLED" if r.returncode else "SURVIVED", first))

print("== mutant discrimination ==")
bad = 0
for name, state, why in rows:
    print(f"{state:9s} {name:22s} {why}")
    if state != "KILLED": bad += 1
print(f"mutants={len(rows)} killed={len(rows)-bad} escaped={bad}")
sys.exit(1 if bad else 0)

# Independent audit of the operator A42 (`a42-400k-gpu-prefill-bottleneck-map`)

**Task ID:** `LN-AUD-A42`  
**Audited revision (read-only snapshot verified `2026-12-30T04:53Z`):**
- [REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a42-400k-gpu-prefill-bottleneck-map/REPORT.md) (`23,804 B`, `sha256:7ea6584c9492aa2b`)
- [prefill_400k_breakdown.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a42-400k-gpu-prefill-bottleneck-map/prefill_400k_breakdown.py) (`35,070 B`, `sha256:cade3a38aca81345`)
- [test_prefill_400k_breakdown.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a42-400k-gpu-prefill-bottleneck-map/test_prefill_400k_breakdown.py) (`8,501 B`, `sha256:5c4f1a6e375baa0c`)

## Verdict: `APPROVE WITH CAVEATS`

A42's deterministic schedule model, FLOP/IU8/wire accounting, ISA residency table, 14 unit tests, and refusal to invent per-kernel wall times are solid and reproducible. The caveats are concrete and change our next engineering move:

1. **Wrong #1 kernel dispatch priority (missed real-silicon anchor):** A42 missed the existing `gfx1151` silicon benchmark for `index_tile<16>` in [PERF_LEDGER.md:65](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/PERF_LEDGER.md#L65) (`16x262144 = 2.063 ms`, `16.66 TOP/s`, 28.0% of peak) and the `index_513_bench` sweep. Anchoring dense index scoring to that silicon measurement pins its real cost at **34.55 to 35.66 s** (reconciling 97.8% of the `stock -> v4b` `-95.16 s` jump) with a **2.67 s** DRAM floor (`AI = 914 OP/B`), whereas `Routed W13 BM64` sits right on the `212 FLOP/B` ridge point (`15.87 s` balanced DRAM floor, `~19 to 21 s` with routing skew) and carries a five-time regression history. **Dense `index_tile<16u, false, true, 1u>` (`kernels/hip/index.hip:96`) should be Dispatch #1 to the implementation team, ahead of `Routed W13 BM64` (#2).**
2. **Wave 6 live silicon disproves the "`~262 s` with `ENGRAM_ALLGATHER_EMBED=0`" premise:** Freshness check of Wave 6 ([master.log:27-29](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/cluster-ab-wave6-20261230/master.log#L27-L29), `2026-12-30T04:53Z`) shows `spellbreak-c-v2` with `ENGRAM_ALLGATHER_EMBED=0` ran **322.9579 s** on 400K cold (`+47.72 s` slower than Wave 5's `275.2419 s` with `EMBED=1`) and `5,254.21 ms` on 5,657-token `edit` (`+709.47 ms` slower), with the exact same `sha=a9c617e61b8d`. Meanwhile our full diff proves `df81ceae`, `V17.9` K-stagger, and `cf04036b` are present in both `cand-c-v6` and `spellbreak-c-v2` with **zero** compiled kernel resource diffs across all 779 kernel and 905 runtime symbols.
3. **Parity is already resolved on both tracks, and A42's `--parity` path for `spellbreak-c-v2` is broken:** Wave 5 archived [fw1-trace.jsonl](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/cluster-ab-wave5-20261230/spellbreak-c-v2-engram-ag-logs/fw1-trace.jsonl) under `spellbreak-c-v2-engram-ag-logs/`, not `spellbreak-c-v2-4d-logs/` as hardcoded in [prefill_400k_breakdown.py:405-406](/workspace/HaloMesh-DSpine-study-20261228/lab/a42-400k-gpu-prefill-bottleneck-map/prefill_400k_breakdown.py#L405-L406). Checking all archived traces directly proves `spellbreak-c-v2` matches `spellbreak-base` (`389.09 s`) **192/192** on 400K cold and matches `spellbreak-a30b` **100%** across all 6 solo 4D cases, and proves `cand-b-v3` (`hip_graphs=1`, before `index_513`/`DIST_INDEX`/`Engram AG`) already produced `cand-c-v4b/v5/v6`'s exact 192 tokens (`sha=9b39541176a7`).
4. **Minor script/table defects:** `prefill_400k_breakdown.py:350` rejects Wave 5's actual live `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS=256` (restricting to `{0, 1, 64}`), and `REPORT.md:57,61` have `0.01 GB` rounding mismatches for `Qb` (`52.30` vs CLI `52.29 GB`) and `Ob` (`77.33` vs CLI `77.32 GB`).

---

## 1. Independent Verification of A42 Tests, CLI Output, and Tables

Executed on CPU 8 (`taskset -c 8 env PYTHONDONTWRITEBYTECODE=1 python3 -B`) with read-only access to the study tree:

- **Unit tests:** `python3 -B -m unittest -v` ran all **14/14 tests PASS in 3.930 s** (`OK`).
- **Track 1 and Track 2 summary table ([REPORT.md:33-36](/workspace/HaloMesh-DSpine-study-20261228/lab/a42-400k-gpu-prefill-bottleneck-map/REPORT.md#L33-L36)):** Every value matches live CLI output across all 6 `(track, rank)` combinations:
  - Track 1 (`cand-c-v6`): launches `207,917 / 207,875 / 207,875`; BF TF `2863.895 / 2863.942 / 2857.108`; IU8 TOP `588.303 / 591.257 / 594.613`; reference s `131.88 / 131.94 / 132.23`.
  - Track 2 (`spellbreak-c-v2`): launches `215,655 / 215,613 / 215,613`; BF TF `2863.892 / 2863.939 / 2857.105`; IU8 TOP `588.303 / 591.257 / 594.613`; reference s `131.99 / 132.05 / 132.34`.
- **Rank 0 Track 1 stage table ([REPORT.md:43-66](/workspace/HaloMesh-DSpine-study-20261228/lab/a42-400k-gpu-prefill-bottleneck-map/REPORT.md#L43-L66)):** Matches CLI JSON across all 24 listed stages except two `0.01 GB` transcription slips:
  - `Qb` read: CLI `52,294,656,000 B` (`52.29 GB`) vs `REPORT.md:57` `52.30 GB`.
  - `Ob` read: CLI `77,324,967,936 B` (`77.32 GB`) vs `REPORT.md:61` `77.33 GB`.
- **Wire accounting ([REPORT.md:107-112](/workspace/HaloMesh-DSpine-study-20261228/lab/a42-400k-gpu-prefill-bottleneck-map/REPORT.md#L107-L112)):** Matches CLI exact bytes (`v4b` `1,164,078,705,852 B`, `v6` `932,553,125,052 B`, Engram TX `251.68712 -> 20.16154 GB`, delta `-231.52558 GB` cluster = `-77.17519 GB/rank`).
- **Concrete bugs found in [prefill_400k_breakdown.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a42-400k-gpu-prefill-bottleneck-map/prefill_400k_breakdown.py):**
  1. **Broken `spellbreak-c-v2` parity lookup (lines 405-406):** The script looks for `cluster-ab-wave5-20261230/spellbreak-c-v2-4d-logs/fw1-trace.jsonl`, whereas the actual Wave 5 archive is `cluster-ab-wave5-20261230/spellbreak-c-v2-engram-ag-logs/fw1-trace.jsonl`. Because of this typo, `--parity` permanently skips `spellbreak-c-v2` even after Wave 5 finished.
  2. **Rejects live `MIN_ROWS=256` (line 350):** Wave 5 actually ran both `cand-c-v6-engram-ag-4d` and `spellbreak-c-v2-engram-ag` with `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS=256`, while `model()` raises `ValueError` for anything outside `(0, 1, 64)`. For `409,647` tokens (`50 * 8,192` full lanes of `4,096` rows plus one `47`-row tail), `min_rows=256` and `min_rows=64` dispatch the exact same `3,200` AG chunks and `2` AR tails, so A42's totals remain numerically identical, but the CLI fails if passed the live flag value.

---

## 2. Audit of `spellbreak-c-v2` (`275.24 s`) vs `cand-c-v6` (`303.55 s`) vs `cand-c-v4b` (`290.38 s`) vs Wave 6 `spellbreak-c-v2-embed0` (`322.96 s`)

### 2.1 Source and Binary Diff Rules Out All Three Hypothesized Kernel Commits

A direct diff between `research128/cand-c-v6-cross/src/kernels/` and `research128/spellbreak-c-v2-cross/src/kernels/` plus ISA audit logs proves that **none** of the three hypothesized commits caused the `-28.31 s` gap:

| Hypothesized cause | Present in `cand-c-v6`? | Present in `spellbreak-c-v2`? | Source location |
|---|---|---|---|
| `df81ceae` (64-row long prefill attention coalescing) | **Yes** | **Yes** | `cand-c-v6` `forward.cpp:1368`, `spellbreak-c-v2` `forward.cpp:1348` (`bulk = e.pipe ? cnt - cnt % kAttnLongRowBatch : 0`) |
| `V17.9` K-stagger (`stagger`, `tshift`, `lshift`) | **Yes** | **Yes** | `linear.hip:217,2546` (`v6`) and `linear.hip:217,2523` (`sb-c-v2`) |
| `cf04036b` (W2 widening for small split queues) | **Yes** | **Yes** | `linear.hip:2418` in both (only affects `dedup` `Size == 16`, not grouped `BM64`) |
| `apply_engram` / `engram_allgather.hpp` / `dist_index.hpp` / `attention_prefill.hpp` / `grouped.hpp` / `collectives.cpp` | Identical | Identical | Same 400K prefill path on both builds |

Compiled GPU kernel resources are also **100% identical** between the two builds:
- `cand-c-v4-cross/kernel-isa.log` (same `libhalomesh_kernels.so` SHA `eda081b9...` shipped in `cand-c-v4b` and `cand-c-v6`) vs `spellbreak-c-v2-cross/kernels-isa.log` (`f6de3ac5...`): **779 common kernels, 0 VGPR/SGPR/LDS/WMMA/BPERM/BFI diffs**.
- `cand-c-v6-cross/runtime-isa.log` vs `spellbreak-c-v2-cross/runtime-isa.log`: **905 common kernels, 0 resource diffs**.
- Only 4 files in `hip/` differ (`dense.hip`, `index.hip`, `linear.hip`, `router.hpp`), all limited to `TopK=3`, `m <= 16` cached GEMM, `m == 9` GEMV, and `query_tile` (`m < 16` vs `m <= 8`, changing only 4 tail calls of `m=15` on rank 2).
- The remaining runtime diffs on the 400K path (`HALOMESH_TIER1_FUSIONS=0` vs `1`, `dspine2` `hc_mean` + `save_predecessor` + `retire_all_consumed`) change modeled reference service by only `0.11 s` (`131.88 s` vs `131.99 s`).

### 2.2 Live Cluster Evidence Including Wave 6 Refutes the "`~262 s` with `EMBED=0`" Assumption

Cross-checking all archived 400K runs including **Wave 6** ([cluster-ab-wave6-20261230/master.log:14-33](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/cluster-ab-wave6-20261230/master.log#L14-L33) and [spellbreak-c-v2-embed0-4d.json](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/cluster-ab-wave6-20261230/spellbreak-c-v2-embed0-4d.json), completed at `04:53Z`) yields a critical correction:

| Arm (Wave) | Track / Mode | `ENGRAM_AG` | `MemAvail` at ready (fw1 / fw2 / fw3 GiB) | Ready temp (C) | `edit` 5,657 tok TTFT (ms) | `400K COLD` TTFT (s) | 400K `sha` |
|---|---|---:|---|---:|---:|---:|---|
| `stock-b8` (W1) | T1 `dspine2`, `graphs=0` | `0` | `5.08 / 4.53 / 4.72` | `33 / 39 / 41` | `4,480.27` | `385.54` | `80cb6ded22bb` |
| `cand-c-v4b` (W3) | T1 `dspine2`, `graphs=1` | `0` | `3.78 / 3.22 / 3.44` | `49 / 54 / 54` | `4,594.81` | `290.38` | `9b39541176a7` |
| `cand-c-v6` (W5) | T1 `dspine2`, `graphs=1` | `1` | `3.55 / 2.99 / 3.13` | `50 / 55 / 55` | `4,576.33` | `303.55` | `9b39541176a7` |
| `spellbreak-base` (W1) | T2 `dfly2`, `graphs=0` | `0` | `4.76 / 4.23 / 4.47` | `44 / 51 / 51` | `4,541.99` | `389.09` | `a9c617e61b8d` |
| `spellbreak-a30b` (W4) | T2 `dfly2`, `graphs=1` | `0` | `4.79 / 4.26 / 4.41` | `51 / 57 / 56` | `5,012.64` | `384.45` | `a9c617e61b8d` |
| `spellbreak-c-v2` (W5) | T2 `dfly2`, `graphs=1` | `1` | `4.58 / 3.99 / 4.11` | `52 / 58 / 57` | `4,544.74` | **`275.24`** | `a9c617e61b8d` |
| `spellbreak-c-v2-embed0` (W6) | T2 `dfly2`, `graphs=1` | **`0`** | `4.87 / 4.23 / 4.37` | `50 / 55 / 54` | **`5,254.21`** | **`322.96`** | `a9c617e61b8d` |

Two direct conclusions follow from this table:

1. **Disabling `ENGRAM_ALLGATHER_EMBED` on `spellbreak-c-v2` did NOT produce `~262 s`. It went the opposite way to `322.96 s` (`+47.72 s`, `+17.3%` slower) and regressed 5,657-token `edit` from `4,544.74 ms` to `5,254.21 ms` (`+709.47 ms`, `+15.6%` slower).** First-principles math matches why `EMBED=1` helps when memory headroom is healthy: cutting `231.53 GB` cluster TX (`77.18 GB/rank`) saves `25.32 s` of Gen3 x4 wire time AND removes `77.18 GB` of **software RoCE (`rxe0`/`rxe1`)** CPU/unified-LPDDR5X copies on Rank 0 ([run_3node_arm.sh:246-247](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/run_3node_arm.sh#L246-L247)), at the cost of only `~6.5 to 8.8 s` of extra `wkv`/add GPU work (an analytical net win of `~16.5 s` before `rxe` memory-contention relief, closely matching `cand-c-v4b` `290.38 s` -> `spellbreak-c-v2` `275.24 s` = `-15.14 s`).
2. **What remains unverified (cannot be blamed on a single knob without telemetry):** Neither our diff nor A42's model can yet explain why `cand-c-v6` (`EMBED=1`, `303.55 s`) was `+13.17 s` slower than `cand-c-v4b` (`290.38 s`) while `spellbreak-c-v2` (`EMBED=1`, `275.24 s`) beat `spellbreak-c-v2-embed0` (`322.96 s`) by `-47.72 s`, nor why `spellbreak` `edit` (5,657 tokens, `EMBED=0`) swung by `15.7%` across waves (`4,542 -> 4,756 -> 5,013 -> 5,254 ms`). Two concrete system confounders stand out and are currently unmeasured:
   - **Memory-headroom cliff on `cand-c-v6`:** `dspine2` (`HALOMESH_DRAFTER_BYTES=6.5 GB` + `dspine2_init_caches`) plus Engram AG's `+256.2 MiB` pushed `framework-2` down to `2.99 GiB` `MemAvail` (vs `3.99 GiB` on `spellbreak-c-v2`). Engram I/O uses `O_DIRECT` (`engram_io.cpp:856`), so this is not page-cache eviction, but TTM/GTT page-pool reclaim or kernel slab/`rxe` pressure under `< 3 GiB` headroom is plausible.
   - **Uncontrolled `n=1` thermal/STAPM/clock or `rxe` variance (plus exact Wave 6 env check):** We did not inspect the full Wave 6 runner script's `extra_env` beyond `master.log:1` (`EMBED=0, max8 K=2`), and none of the Wave 1-6 runs recorded per-step GPU timestamps, `sclk`/`fclk`/STAPM wattage (`PERF_LEDGER.md:237` already showed STAPM `113 W -> 100 W` adds `+5.4%` on `pp4k`), or `rxe` retransmit/drop counters. Before making any policy call on `ENGRAM_ALLGATHER_EMBED`, run a short interleaved `ABBA` with per-step timestamps, `MemAvail`, `sclk`/`fclk`/power, and `rxe` stats.

(Also note: Wave 5 `spellbreak-c-v2-4d.json` completed after A42's readout. Its previously "pending" Mixed S8 result is `29.52 tok/s` aggregate / `3.79` slowest / `1.9` rolling-10s floor / `653.92 ms` worst p99, matching `cand-c-v4b` `30.61 / 3.83 / 1.8 / 663.94` and slightly ahead of `cand-c-v6` `28.98 / 3.67 / 1.8 / 769.83`.)

---

## 3. Audit of Parity, Kernel ISA, Silicon-Anchored Breakdown, and Kernel Ranking

### 3.1 Parity Resolution (`spellbreak-c-v2` `sha=a9c617e61b8d` Is 100% Exact)

Direct token-ID comparison across all 10 archived 400K traces settles both parity questions A42 left open:

| Pair compared (409,647-token cold greedy, 192 tokens) | Result |
|---|---|
| `spellbreak-c-v2` (`275.24 s`) vs `spellbreak-base` (`389.09 s`, `graphs=0`, no `index_513`/`DIST_INDEX`/`AG`) | **192/192 exact token-ID match** |
| `spellbreak-c-v2` vs `spellbreak-a30b` (`384.45 s`, `graphs=1`, no `index_513`/`DIST_INDEX`/`AG`) | **192/192 exact match** (and **100% exact match across all 6 solo 4D cases**: `pt=37, 72, 5657, 409647 cold, 409647 warm, 409698 tool-return`) |
| `spellbreak-c-v2` vs `cand-c-v4b` / `stock-b8` | First diff at **token 22**: `dspine2` emits `,` (`14`) before `[1895, 4935, 40562, 509]`; `dfly2` omits `,`. That is a `dfly2` (`TIER1=0`) vs `dspine2` (`TIER1=1`) decode-path 1-ULP near-tie, unrelated to `index_513`, `DIST_INDEX`, or `Engram AG`. |
| `cand-b-v3` (`graphs=1`, no `index_513`/`DIST_INDEX`/`AG`) vs `cand-c-v4` / `v4b` / `v5` / `v6` | **192/192 exact match (`sha=9b39541176a7`)** |
| `cand-b-v3` vs `stock-b8` (`graphs=0`) | First diff at **token 166** (`40562` vs `9466`). |

**Key takeaway:** Neither `index_513`, `DIST_INDEX`, nor `ENGRAM_ALLGATHER_EMBED` caused a single greedy token shift on either track. Track 1's token-166 shift entered earlier with `hip_graphs=0 -> 1` in `cand-b-v3` (consistent with `spellbreak-a30` shifting at token 164 while `spellbreak-a30b` and `spellbreak-c-v2` match `spellbreak-base` 192/192). Sampled distribution parity remains unmeasured, as A42 rightly noted.

### 3.2 ISA Audit Verification

All VGPR, SGPR, LDS, static WMMA, thread-count, and WGP residency numbers in [REPORT.md:74-86](/workspace/HaloMesh-DSpine-study-20261228/lab/a42-400k-gpu-prefill-bottleneck-map/REPORT.md#L74-L86) match `cand-c-v4b-cross/runtime-isa.log`, `cand-c-v6-cross/runtime-isa.log`, and `spellbreak-c-v2-cross/runtime-isa.log` verbatim (`wave32`, 0 spills, 0 scratch, 0 FP64).

### 3.3 Silicon-Anchored Reconciliation of Dense Index Scoring (Missed by A42)

A42 noted that `stock -> v4b` saved `95.16 s`, then left dense index scoring unanchored between `11.6 s` (at `50.54 TOP/s`) and `50.30 s` (attributing all `-95.16 s` to scoring). Two existing primary measurements in the repo pin dense index scoring tightly:

1. **Direct `gfx1151` silicon benchmark ([PERF_LEDGER.md:65](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/PERF_LEDGER.md#L65), V14b):**
   - `index_tile<16>` at `16 x 262,144` = `2.063 ms` -> `(16 * 262,144 * 32 * 256) / 2.063e-3` = **`16.66 TOP/s`** (**28.0%** of `59.392 TOP/s` peak).
   - `64 x 65,536` = `1.999 ms` (`17.19 TOP/s`); `16 x 65,536` = `0.512 ms` (`16.78 TOP/s`).
   - Applying `16.66 to 17.19 TOP/s` to the actual distributed dense IU8 work (`587.59 TOP` rank 0, `593.90 TOP` rank 2) gives **`34.18 to 35.66 s`** (replicated `stock` dense IU8 work of `1,719.52 TOP` gives **`100.0 to 103.2 s`**).
2. **Cross-check via `index_513_bench` ([run.log](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/index_513_bench/run.log)):**
   - At `N=409,600, M=64`, selection drops from `3.880 ms` (`baseline`) to `0.598 ms` (`shortlist`, `6.48x`). Integrating across the 400K schedule's lengths gives `stock` select `~24.00 s` -> `v4b` select `~1.94 s` (**`-22.06 s`**).
   - Summing the four changes from `stock-b8` to `cand-c-v4b`:
     - `DIST_INDEX` dense scoring cut (`103.20 -> 35.66 s`): **`-67.54 s`**
     - `index_513` selection cut (`24.00 -> 1.94 s`): **`-22.06 s`**
     - `cand-b-v3` `hip_graphs=1` delta (`385.54 -> 380.77 s`): **`-4.77 s`**
     - `index_allgather` wire addition: **`+1.32 s`**
     - **Total predicted delta: `-93.05 s` vs measured `-95.16 s` (97.8% match).**

### 3.4 Offline `gfx1151` Disassembly Comparison of the Top 4 GPU Kernels

Offline `llvm-objdump --mcpu=gfx1151` on a temporary read-only copy of `cand-c-v6-cross/kernel/libhalomesh_kernels.so` directly explains *why* `Dense index 16` is the cleanest, highest-confidence #1 target over `Routed W13 BM64`, `Routed W2 BM64`, and `MLA prefill`:

| Rank | Kernel (`file:line`) | Silicon-anchored time (400K) | Compiled ISA (`VGPR/SGPR/LDS/WMMA`) | Residency (`CTAs/WGP`, `waves/SIMD`) | Achieved rate (% of 59.4 peak) | True DRAM floor (`243.6 GB/s`) & AI | Disassembly bottleneck & risk |
|---:|---|---:|---|---|---|---:|---|
| **#1** | **`Dense index 16`** `index_tile<16u,false,true,1u>` ([index.hip:96](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v6-cross/src/kernels/hip/index.hip#L96)) | **`34.6 - 35.7 s`** (`PERF_LEDGER.md:65`) | `111 / 40 / 27,072 B / 8` (`256` thr) | `4 / 8` (LDS-bound; VGPR allows `6 / 12`) | **`16.66 TOP/s` (28.0%)** | **`2.67 s`** (`AI = 914 OP/B`, 4.3x above ridge; Q `2.36 MiB` fits in L2/MALL) | **Untouched since V14b.** Hot `r=0..15` loop (`384` insns / `8` WMMAs): **3 hard `vmcnt(0)` stalls + 2 barriers** per `8` WMMAs, zero prefetch despite `query[2]` already allocated, **16x redundant LDS `key`/`ks` reloads**, `215` VALU (`26.9`/WMMA) incl. `32` `mul 0.25f`/row. **Zero prior failed rewrites.** Realistic gain: **1.9x to 2.4x (`16 to 21 s` saved)**. |
| **#2** | **`Routed W13 BM64`** `grouped_project<true,false,64u,Panel::padded>` ([linear.hip:1798](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v6-cross/src/kernels/hip/linear.hip#L1798)) | **`~46.53 s`** (2/3 of `81.43 s` proxy) | `175 / 62 / 52,608 B / 32` (`256` thr) | `2 / 4` (LDS-bound `> 43,520 B`) | **`17.44 TF/s` (29.4%)** | **`15.87 s` balanced** (`AI = 210 FLOP/B`, right on ridge; **`~19 to 21 s`** with 1.25-1.35x routing skew) | Already tuned through V17.8 (`ActTile` + VOPD + K-stagger). Hot loop (`966` insns / `32` WMMAs) has `569` VALU (`17.8`/WMMA) with mandatory `128` `v_rndne_f32` (K32 exactness) + `80` `v_perm_b32`. **5 prior rewrites all regressed** (`+8%` to `+122%`, incl. 144-VGPR / 26 KB streaming `+43.1%`). Realistic gain via LDS stage reuse (`<= 43,520 B`, 3 CTAs/WGP): **1.35x to 1.65x (`11 to 18 s` saved)**. |
| **#3** | **`Routed W2 BM64`** `grouped_project<false,false,64u,Panel::padded>` ([linear.hip:1798](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v6-cross/src/kernels/hip/linear.hip#L1798)) | **`~23.27 s`** (1/3 of `81.43 s` proxy) | `130 / 44 / 35,072 B / 32` (`256` thr) | `3 / 6` (LDS-bound `> 32,768 B`) | **`17.44 TF/s` (29.4%)** | **`9.19 s`** (`AI = 182.6 FLOP/B`, already BW-bound!) | Already at `6` waves/SIMD and slightly BW-bound. Cutting LDS to `<= 32,768 B` (`4 / 8`) gives smaller upside (`~6 to 10 s`). |
| **#4** | **`MLA prefill`** `attention_prefill` ([attention_prefill.hpp](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v6-cross/src/kernels/hip/attention_prefill.hpp)) + `bank_batch` + `heads<16>` | `15.17 s` ref (`+5.30 s` bank + `7.65 s` `heads<16>`) | `192 / 42 / 58,448 B / 32` (`512` thr) | `2 / 8` (VGPR & LDS matched) | PV loop `7.25` VALU/WMMA (~76% issue util) | `15.17 s` one-pass (`8.16 s` private bank R+W) | Already V2-tuned to 8 waves/SIMD. Streaming private KV directly into `attention_prefill` is a good #4 follow-up (`<= 8.2 s` BW cap, partially cached). |

**Honest realism check on the `128.5 s` (`3x`) target:** A42 is right that no single GPU kernel gets from `275.24 s` to `<= 128.5 s` (we need `146.7 s` total savings). Even stacking realistic wins from #1 `Dense index 16` (`-16 to -21 s`), #2 `Routed W13 BM64` (`-11 to -18 s`), #3 `Routed W2 BM64` (`-6 to -10 s`), #4 `MLA + private bank` (`-5 to -8 s`), and #5 `FP8 GEMM / HC` (`-6 to -10 s`) reaches roughly `~210 to 230 s` on current Gen3/rxe hardware (`-45 to -67 s`), requiring Bucket 2 hardware upgrades (rank-0 hardware `irdma` + Gen4 x4 links + sustained 149 W cooling/fan control) plus further structural overlap to approach `192 s` or `128.5 s`.

---

## 4. Exact #1 Concrete `gfx1151` HIP Kernel Optimization for the implementation team

### Target
- **File:** [kernels/hip/index.hip](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v6-cross/src/kernels/hip/index.hip#L94-L212) (lines 94-212, and launch wrapper lines 544-601)
- **Kernel:** `index_tile<16u, false, true, 1u>` (entry point `hm_index_iu8_with_maxima`)
- **Current compiled metrics (`gfx1151`, verified in `runtime-isa.log` and ELF `.kd`):**
  - `111 VGPR / 40 SGPR / 27,072 B LDS / 8 static v_wmma_i32_16x16x16_iu8 / 256 threads (8 wave32s)`
  - `4 CTAs/WGP`, `8 waves/SIMD` (LDS-bound; VGPR cap allows `6 CTAs/WGP`, `12 waves/SIMD`)
  - `.kd rsrc1 = 0xe0af0015`, `float_mode = 0xf0` -> **`fp32_denorm = 3` (IEEE FP32 denorms preserved)**, zero `s_denorm_mode` overrides
  - Measured silicon throughput: **`16.66 TOP/s` (`28.0%` of `59.392 TOP/s`)** at `16 x 262,144` (`2.063 ms`), costing **`34.6 to 35.7 s`** on 400K cold prefill despite a **`2.67 s` DRAM floor (`AI = 914 OP/B`)**

### Verified Current LDS Layout (`27,072 B` exact)
`base[16]` (`128 B`) + `lengths[16]` (`64 B`) + `key[8][64]` (`8,192 B`) + `query[2][8][32]` (`8,192 B`) + `ks[4][64]` (`1,024 B`) + `qs[2][4][32]` (`1,024 B`) + `weights[2][32]` (`256 B`) + `partial[2][16][64]` (`8,192 B`) = `27,072 B`.

### Target 0-ULP Bit-Exact Lossless Transformation (5 Concrete Changes, Zero Algorithmic Approximation)

1. **Keep `key[0..7][col]` (`32` VGPRs) and `ks[0..3][col]` (`4` VGPRs) resident in VGPRs across `r = 0..rows-1`:**
   - Each thread `t` only ever reads its own column `col = (t / 64) * 16 + (t % 16)`. Today the kernel re-reads all 8 `Bytes` (`8 ds_load_b128`) and 4 `ks` (`4 ds_load_b32`) from LDS on all 16 query iterations.
   - Load `key_reg[0..7]` and `ks_reg[0..3]` from LDS into VGPRs only inside the `if (!src || src != cached || count > cached_len)` refresh path (which runs **once** per 64-key CTA in dense single-sequence prefill!). This eliminates **`128 ds_load_b128` + `64 ds_load_b32`** per CTA.
2. **True software-pipelined async double-buffering into the existing `query[2]` / `qs[2]` / `weights[2]` LDS slots:**
   - Today `query[2]` is double-buffered only to avoid one extra barrier while performing zero latency hiding (`global_load -> vmcnt(0) -> unpack -> ds_store -> global_load qs -> vmcnt(0) -> global_load weights -> vmcnt(0) -> sync_lds -> 8 WMMAs`).
   - Prologue before `r = 0`: load and unpack row `0` into slot `0` (and load `key` into LDS -> `sync_lds()` -> pull `key_reg[0..7]`, `ks_reg[0..3]` into VGPRs).
   - Inside `for (r = 0; r < rows; ++r)`:
     - Immediately issue raw un-unpacked `uint16_t` loads (4 x `uint16_t` = `uint64_t` per thread for `q_next`, plus `uint8_t` `qs_next` for `j < 4`, plus `float w_next` for `j == 0`) for the next active row `r_next` into temporary VGPRs **before** executing the `8` WMMAs of row `r`.
     - Run the `8` WMMAs and FP32 accumulation for row `r` (completely overlapping `r_next` global memory latency with WMMA + epilogue!).
     - Only after WMMA finishes, unpack `q_next` (`fragment()`) and write `query[slot ^ 1]`, `qs[slot ^ 1]`, `weights[slot ^ 1]`, followed by a **single** `sync_lds()`.
     - Guard speculative prefetch strictly with `if (r_next < rows && base[r_next])` so no out-of-bounds query/page reads ever occur.
3. **Shrink `partial[2][16][64]` (`8,192 B`) to `partial[2][64]` (`512 B`) and fuse logit/maxima writes per row:**
   - Cutting `partial` from `8,192 B` to `512 B` drops total LDS from **`27,072 B` to `19,392 B`** (`19,456 B` rounded to 512 B -> **`6 CTAs/WGP`, `12 waves/SIMD`** if VGPRs stay `<= 144`, or **`5 CTAs/WGP`, `10 waves/SIMD`** up to `168` VGPRs, up from `4 / 8` today!).
   - In iteration `r`: `group == 0 && !half` writes `partial[slot][col] = total` before the existing `sync_lds()`. After `sync_lds()`, `group == 1 && !half` computes `total = total_g1 + partial[slot][col]` (preserving the **exact** `partial[1] + partial[0]` addition order at [index.hip:196](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v6-cross/src/kernels/hip/index.hip#L196)!), checks `isfinite(total)`, stores `p.logits[size_t(first + r) * width + pos]`, computes the 8-lane block max via `exchange<4>`, `exchange<2>`, `exchange<1>` (lanes `0..7` and `8..15` inside `group == 1 && !half` are already contiguous 8-key blocks!), and stores `emitted_key(...)` to `targets[0]`.
   - **Critical edge case:** When `!base[r]` (the row's `len <= start`), the fused write path must still emit `-INFINITY` to `logits` and `emitted_key(0, pos / 8, len)` to `maxima`, matching the original epilogue ([index.hip:191-210](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v6-cross/src/kernels/hip/index.hip#L191-L210)) bit-for-bit.
4. **Provably 0-ULP bit-exact `0.25f` folding into `qs` + uniform `qs`/`weights` layout:**
   - **Verified exactness proof (CPU-8 exhaustive IEEE-754 float32 test with `fp32_denorm=3`):** Storing `qs[slot][j][h] = scale(q[64 + j]) * 0.25f` at load time and computing `float(d[i]) * qs_25 * ks` produces **0 bit differences** across all 256 `scale(0..255)` values and full integer dot range `|d| <= 524,288` (removing `32` `v_mul_f32` per row = `512` VALU/CTA).
   - **DO NOT fold `0.25f` into `ks` and DO NOT pre-multiply `qs * ks`:** Verified counterexample `d=2, qs=scale(254)=2^127, ks=scale(10)=2^-117`: original `((2 * 0.25) * 2^127) * 2^-117 = 512.0f` (finite), whereas `(2 * 2^127) * (2^-117 * 0.25) = +Inf` (falsely triggers `reject(err)`!). Similarly, `d=0` with `qs * ks = +Inf` turns `0.0f` into `NaN`.
   - Note that `head + 2 * i + half` is constant across all 16 lanes of a half-wave; lay out `qs` / `weights` as `[slot][b][group][half][8]` (or load via `ds_load_b128` / SGPR broadcast) to eliminate the `20` `ds_load_2addr_b32` per row.
5. **Phase B follow-up (benchmark after Phase A on idle `gfx1151`):** If `global_load` + `fragment()` query unpack still exceeds 15% of runtime, tile `KTile = 2` or `4` consecutive 64-key blocks per CTA (or test `Rows = 32` when `m >= 32`) while keeping `<= 25,600 B` LDS (`>= 5 CTAs/WGP`) to cut the `4,096x` query reload/unpack overhead by 2x to 4x.

### Mandatory Acceptance Gates for the implementation team
- **ISA audit (`audit_isa.py gfx1151`):** `wave32`, `0` spills, `0` private scratch, `0` FP64, target `<= 144 VGPR` (hard cap `<= 168 VGPR`), `<= 21,504 B LDS` (`>= 5 CTAs/WGP`, target `6 CTAs/WGP = 12 waves/SIMD`), `.kd` `fp32_denorm == 3`.
- **0-ULP bit-exact parity:** Match current `index_tile<16u, false, true, 1u>` bit-for-bit on `logits`, `maxima`, and `err` across all `index` CTests plus boundary cases: `scale(0/1/2/254/255)` (subnormals, overflow, NaN), partial tail `n` (`409647`, `n % 64 != 0`), ragged `lengths[r]` (including `lengths[r] <= start`, `lengths[r] > n`), multi-sequence page changes mid-tile (`src != cached`), and `count > cached_len`.
- **Isolated `gfx1151` ABBA target:** Beat V14b baseline (`16x262144 = 2.063 ms`, `16.66 TOP/s`; `64x65536 = 1.999 ms`) to **>= 30 TOP/s (`<= 1.15 ms` on `16x262144`, >= 1.8x speedup)** with zero regression on short `m <= 8` or compact paths.

# Unified 3-Rank Flash 422B Ledger (`LD318`, `LD320`, `LH390`, `LH391`)

Status: dev-only CPU reconciliation and analytical ledger (`CPU 9`, `nice -n 19`, `prlimit --as=536870912`). Zero GPU/HIP runs, zero `hipcc` invocations, zero model weights loaded, zero tracked edits.

## Summary

- **Kit reconciliation:** All four Round Z kits (`LD318`, `LD320`, `LH390`, `LH391`) reconcile to `0 B` residual against `schema-342/manifest.tsv`, `probe-sim.log`, and `target-4.log`.
- **Double-count bug caught in `LH391`:** `lh391-kit/analyze_lh391.py:640` adds `(2/3) * 158,429,184 = 105,619,456 B` (`100.73 MiB/rank`) for replicated trunk indexer weights on top of `NON_ROUTED_REPLICATED_B = 230,768,460 B`, which already contains all 84 trunk `indexer.*` tensors (`schema-342/manifest.tsv`). True `LH391` `139,264` `Full_TP` `Ring112` headroom (with `1.0x` MTP routed, `0 MiB` frag cushion, flat `2 GiB` scratch, `128 GiB` node minus `3 GiB` reserve) is **`8,941,408,288 B` (`8.3273 GiB/rank`)**, not `8.2290 GiB/rank` (`+2.0263 GiB/rank` saved vs `routed-363`'s `6.3010 GiB/rank`).
- **Two omitted `CP3` / `Ring112` terms added explicitly:**
  1. MTP `blk.52` `indexer.*` (`7` tensors, `13,202,432 B`) must be replicated under `CP3` if MTP non-routed tensors are TP3-sharded (`+8,801,621 B/rank`).
  2. If MTP `blk.52` routed MXFP4 (`5,989,466,112 B`) also uses `Ring112` (`1.5x`) instead of `S6` (`1.0x`), it adds `+998,209,536 B/rank` (`+0.9297 GiB/rank`). Both `1.0x` and `1.5x` MTP rows appear in the tables below.
- **`131K` and `262K` fit verdict (`3 x 128 GiB`, `3 GiB` OS reserve, `2 GiB` scratch pool, `512 MiB` frag cushion):**
  - `S6_1x + cp3_f16` fits **every** cell (`131K`/`262K`, `C = 1, 2, 4`) with **`+36.269 GiB` to `+41.294 GiB`** headroom.
  - `S6_1x + replicated_f16` also fits every cell (`+25.060 GiB` to `+39.898 GiB`), at the cost of extra KV/idxK RAM and overflowing the `32 MiB` MALL at `pinned_n_kv >= 131,328`.
  - `Ring112_15x + replicated_f16` (with `1.5x` MTP routed) **fails** at `131K C=4` (`-0.933 GiB`), `262K C=2` (`-0.847 GiB`), and `262K C=4` (`-9.338 GiB`).
  - `Ring112_15x + cp3_f16` (with `1.5x` MTP routed) **fits every cell**, including `262K C=4` (`+1.871 GiB` with `512 MiB` frag cushion, `+2.371 GiB` without).
- **`CP3` vs replicated KV verdict:** Choose **Option 2c (contiguous `CP3` cell-sharded KV + parallel `idxK` + exact `top-2048` merge + serial 2-hop `r0 -> r1 -> r2` online-softmax `(O, m, l)` chain)** when strict `0-ULP` parity with `observed.hpp:2112-2129` is mandatory. It keeps `0-ULP` bit-exactness across `1,000/1,000` randomized `libm fmaf/expf` trials, moves zero raw KV cells (`134,822 B` L1/hop at `M4`), cuts `KV + idxK + meta` RAM by `3.0x`, and keeps `1L idxK F16` inside the `32 MiB` MALL even at `262,400` tokens (`21.354 MiB`).

## 1. Verified Equations vs Analytical Projections

### A. Verified exact byte counts and observed logs (`0 B` residual)

Every row in `ledger.py::reconcile_all_kits()` checks out to `0 B`:

| Source / Check | Exact Formula / Breakdown (bytes) | Total (bytes) | Residual |
| :--- | :--- | ---: | ---: |
| Trunk `1,348` tensors by dtype (`LD318` + `schema-342`) | `215,620,780,032` MXFP4 + `26,595,295,232` fixed BF16 (`504` tensors, `LD318`) + `439,603,532` F32 (`770` tensors) + `2,952,790,016` `token_embd` + `2,952,790,016` `output` | `248,561,258,828` | `0` |
| Trunk `1,348` tensors by `tp3_split` (`schema-342`) | `215,620,780,032` routed + `2,952,790,016` `token_embd` + `230,768,460` replicated (`586` tensors, includes `158,429,184` `indexer.*`) + `29,756,920,320` sharded (`689` tensors, includes `output.weight`) | `248,561,258,828` | `0` |
| 6-shard GGUF container (`gg-tree.json`) | `248,561,258,828` tensors + `19,272,628` metadata/alignment padding | `248,580,531,456` | `0` |
| `full-a/probe-sim.log` `shared` | `26,595,295,232 + 439,603,532 + 2,952,790,016 - 141,115,392` (dense-bypassed `idx` weights) `+ 4 * 5632 * 2` (`4` embd rows) | `29,846,618,444` | `0` |
| `target-4.log` `logical_m4` (real 52-block CPU replay, `u_sum=1,133`) | `29,846,618,444 + 1,133 * 11,698,176` (`0` ties, `u` in `[25..37]`, mean `31.472`) | `43,100,651,852` | `0` |
| `target-4.log` `logical_serial` | `4 * (29,846,618,444 - 45,056) + 45,056 + 1,440 * 11,698,176` | `136,231,712,048` | `0` |
| `LH390` MTP `blk.52` (`26` unique tensors, `0` aliases) | `5,989,466,112` MXFP4 (`2`) + `526,254,080` BF16 (`11`) + `11,881,472` F32 (`13`) | `6,527,601,664` | `0` |
| Vision `mmproj` (`gg-tree.json`, `276` parent keys) | BF16 projector (`TP3` ceil: `1,143,513,088 B/rank`) | `3,430,539,264` | `0` |
| `LD320` rank 0/1 `U=36` standalone arena | `141,004,800` resident experts (already in trunk pool) + `679,872` non-weight inputs/targets/guards | `141,684,672` | `0` |
| `LD320` rank 2 `U=36` standalone arena | `139,124,736` resident experts + `674,752` non-weight inputs/targets/guards | `139,799,488` | `0` |
| `LH391` `139,264` `Ring112` anchor vs `routed-363` | `routed-363`: `6,765,662,975 B` (`6.3010 GiB`); `LH391` w/ bug: `8,835,788,832 B` (`8.2290 GiB`); **corrected**: `8,941,408,288 B` (`8.3273 GiB`) | `+105,619,456` fix | `0` |

Note on `target-4.log` memory samples: `target-4.log` recorded `MemAvailable` lows of `3,389,706,240 B` (`3.157 GiB`) on rank 0, `4,793,499,648 B` (`4.464 GiB`) on rank 1, and `4,790,083,584 B` (`4.461 GiB`) on rank 2 during the live service snapshot (`quiet, same three services`). That reflects the **currently loaded service** on the cluster, not Flash, and confirms rank 0 already sits close to the `3.0 GiB` OS reserve floor under production services.

Note on the `+1.21 GiB/rank` figure in the prompt:
- Exact `12L` trunk `KV + idxK F16` delta at `131,072` (`1.8750 - 0.6250`) is **`+1.2500 GiB/rank`**.
- Exact `12L + 1L MTP` `KV + idxK F16 + ld272 meta` minus `blk.52` `idx` replication at `pinned_n_kv = 131,328`, `C = 1` is **`+1.3954 GiB/rank`** (`+1.3927 GiB/rank` at `131,072`).
- `1.2129 GiB` arises from subtracting `LH391`'s `trunk_state_cp3_f16_per_rank` (`0.6621 GiB`, which includes `GDP`) from `12L KV + idxK F16` (`1.8750 GiB`, which excludes `GDP`).

### B. Analytical projections and unverified inputs (not measured on silicon)

- Per-token `FP8+s` KV/idxK numbers (`528 B` + `132 B`) are **quarantined** because `schema-342` `F13` and `LH391` confirmed upstream `llama.cpp` emits zero `k_cache_s`/`v_cache_s` scale tensors for Flash.
- `32 MiB` MALL LRU hit rates assume an idealized cyclic sequential scan over `64 KiB` quanta with zero competing traffic from weights, activations, or `GDP` layers.
- `routed-363`'s `ROTATION_SLACK_BYTES = 32 MiB` and our `DEFAULT_FRAG_CUSHION_BYTES = 512 MiB` / `FLAT_SCRATCH_POOL_BYTES = 2 GiB` / `RDMA_CTRL_SIGNALS_BYTES = 16 MiB` are conservative engineering budgets pending real Flash allocator and prefill peak-RSS measurements.
- No wall-clock ms or tok/s claim is derived here. `LD320`'s `1.8130` ratio is from a synthetic timing formula.

## 2. 3-Rank Memory Fit Tables (`128 GiB`/node, `3 GiB` OS reserve)

Every row satisfies exact byte conservation:
`weights + state + scratch + frag + 3 GiB OS reserve + headroom == 137,438,953,472 B` (`128.000 GiB`).

- **Weights** include `trunk routed` (`S6_1x`: `71.87 GB`, `Ring112_15x`: `107.81 GB`), `non-routed sharded + 32 MiB rot slack` (`9,952,527,872 B`), `non-routed replicated` (`230,768,460 B`, already containing all `158,429,184 B` trunk `indexer.*`), `token_embd` TP3 worst rank `87,392` rows (`984,383,488 B`), `MTP blk.52` routed (`1.0x`: `1,996,523,520 B`; `1.5x`: `2,994,733,056 B`), `MTP` non-routed (`179,378,518 B` repl; `188,180,139 B` under `CP3` replicating `blk.52` `indexer.*`), `vision mmproj` TP3 (`1,143,513,088 B`; add `+2.130 GiB` if replicated), and `GGUF` metadata/padding (`19,272,628 B`). Load-time temporary flat vision gather arena (`vision_shard.hpp:31`) is released before steady-state serving and is excluded from steady-state resident bytes.
- **State (`x C`)** includes `12L` trunk `KV` + `idxK` + `ld272` metadata (`44 B/cell + bitset`) + `40L` `GDP` rectangular state + `kConvWin=7` + `2-bank T=4` journal (`14/40` heads = `39,782,400 B/stream`) + `MTP blk.52` `KV F16` + `idxK` + `ld272` metadata + `pending_h` (`22,528 B`) + control staging (`128 B`).
- **Scratch** itemizes `LD320` non-weight staging (`679,872 B * C`), `T=4` HC/FFN/logits (`5,185,536 B * C`), `1L M4` `idx` scores (`700,416..16,793,600 B`), `b8` `kGatherBytes` ping-pong (`20,971,520 B`), `CP3` merge staging (`723,968 B * C`), `RDMA` ctrl/signals (`16,777,216 B`), and remaining prefill-chunk pool so total scratch equals `2.000 GiB` with zero double-counting.
- **Frag** = `(5 + C) * 2 MiB` arena alignment (`vision_shard.hpp:8`) + `512 MiB` cushion. Subtract `0.500 GiB` from `Frag` (add `+0.500 GiB` to `Headroom`) for the `0 MiB` cushion case matching `routed-363`.

### Table 2A: `N = 131,072` (`pinned_n_kv = 131,328` for `M4` round starting at `131,072`), `512 MiB` frag cushion

| C | Layout | MTP routed | Weights (GiB) | State (GiB) | Scratch (GiB) | Frag (GiB) | Total incl. 3 GiB | Headroom (GiB) | Status |
| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `S6_1x+replicated_f16` | 1.0x | 80.448 | 2.142 | 2.000 | 0.512 | 88.102 | +39.898 | FIT |
| 1 | `S6_1x+cp3_f16` | 1.0x | 80.456 | 0.739 | 2.000 | 0.512 | 86.706 | +41.294 | FIT |
| 1 | `Ring112_15x+replicated_f16` | 1.5x | 114.846 | 2.142 | 2.000 | 0.512 | 122.500 | +5.500 | FIT |
| 1 | `Ring112_15x+cp3_f16` | 1.5x | 114.854 | 0.739 | 2.000 | 0.512 | 121.105 | +6.895 | FIT |
| 1 | `Ring112_15x+cp3_f16` | 1.0x | 113.925 | 0.739 | 2.000 | 0.512 | 120.175 | +7.825 | FIT |
| 1 | `S6_1x+cp3_fp8s_unverified` | 1.0x | 80.456 | 0.430 | 2.000 | 0.512 | 86.398 | +41.602 | QUARANTINED |
| 2 | `S6_1x+replicated_f16` | 1.0x | 80.448 | 4.285 | 2.000 | 0.514 | 90.246 | +37.754 | FIT |
| 2 | `S6_1x+cp3_f16` | 1.0x | 80.456 | 1.478 | 2.000 | 0.514 | 87.447 | +40.553 | FIT |
| 2 | `Ring112_15x+replicated_f16` | 1.5x | 114.846 | 4.285 | 2.000 | 0.514 | 124.645 | +3.355 | FIT |
| 2 | `Ring112_15x+cp3_f16` | 1.5x | 114.854 | 1.478 | 2.000 | 0.514 | 121.846 | +6.154 | FIT |
| 2 | `Ring112_15x+cp3_f16` | 1.0x | 113.925 | 1.478 | 2.000 | 0.514 | 120.916 | +7.084 | FIT |
| 2 | `S6_1x+cp3_fp8s_unverified` | 1.0x | 80.456 | 0.861 | 2.000 | 0.514 | 86.830 | +41.170 | QUARANTINED |
| 4 | `S6_1x+replicated_f16` | 1.0x | 80.448 | 8.570 | 2.000 | 0.518 | 94.535 | +33.465 | FIT |
| 4 | `S6_1x+cp3_f16` | 1.0x | 80.456 | 2.955 | 2.000 | 0.518 | 88.929 | +39.071 | FIT |
| 4 | `Ring112_15x+replicated_f16` | 1.5x | 114.846 | 8.570 | 2.000 | 0.518 | 128.933 | -0.933 | **NO-FIT** |
| 4 | `Ring112_15x+cp3_f16` | 1.5x | 114.854 | 2.955 | 2.000 | 0.518 | 123.327 | +4.673 | FIT |
| 4 | `Ring112_15x+cp3_f16` | 1.0x | 113.925 | 2.955 | 2.000 | 0.518 | 122.398 | +5.602 | FIT |
| 4 | `S6_1x+cp3_fp8s_unverified` | 1.0x | 80.456 | 1.722 | 2.000 | 0.518 | 87.695 | +40.305 | QUARANTINED |

### Table 2B: `N = 262,144` (`pinned_n_kv = 262,400` for `M4` round starting at `262,144`), `512 MiB` frag cushion

| C | Layout | MTP routed | Weights (GiB) | State (GiB) | Scratch (GiB) | Frag (GiB) | Total incl. 3 GiB | Headroom (GiB) | Status |
| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `S6_1x+replicated_f16` | 1.0x | 80.448 | 4.244 | 2.000 | 0.512 | 90.203 | +37.797 | FIT |
| 1 | `S6_1x+cp3_f16` | 1.0x | 80.456 | 1.439 | 2.000 | 0.512 | 87.407 | +40.593 | FIT |
| 1 | `Ring112_15x+replicated_f16` | 1.5x | 114.846 | 4.244 | 2.000 | 0.512 | 124.601 | +3.399 | FIT |
| 1 | `Ring112_15x+cp3_f16` | 1.5x | 114.854 | 1.439 | 2.000 | 0.512 | 121.805 | +6.195 | FIT |
| 1 | `Ring112_15x+cp3_f16` | 1.0x | 113.925 | 1.439 | 2.000 | 0.512 | 120.876 | +7.124 | FIT |
| 1 | `S6_1x+cp3_fp8s_unverified` | 1.0x | 80.456 | 0.823 | 2.000 | 0.512 | 86.791 | +41.209 | QUARANTINED |
| 2 | `S6_1x+replicated_f16` | 1.0x | 80.448 | 8.487 | 2.000 | 0.514 | 94.449 | +33.551 | FIT |
| 2 | `S6_1x+cp3_f16` | 1.0x | 80.456 | 2.879 | 2.000 | 0.514 | 88.848 | +39.152 | FIT |
| 2 | `Ring112_15x+replicated_f16` | 1.5x | 114.846 | 8.487 | 2.000 | 0.514 | 128.847 | -0.847 | **NO-FIT** |
| 2 | `Ring112_15x+cp3_f16` | 1.5x | 114.854 | 2.879 | 2.000 | 0.514 | 123.246 | +4.754 | FIT |
| 2 | `Ring112_15x+cp3_f16` | 1.0x | 113.925 | 2.879 | 2.000 | 0.514 | 122.317 | +5.683 | FIT |
| 2 | `S6_1x+cp3_fp8s_unverified` | 1.0x | 80.456 | 1.646 | 2.000 | 0.514 | 87.616 | +40.384 | QUARANTINED |
| 4 | `S6_1x+replicated_f16` | 1.0x | 80.448 | 16.975 | 2.000 | 0.518 | 102.940 | +25.060 | FIT |
| 4 | `S6_1x+cp3_f16` | 1.0x | 80.456 | 5.757 | 2.000 | 0.518 | 91.731 | +36.269 | FIT |
| 4 | `Ring112_15x+replicated_f16` | 1.5x | 114.846 | 16.975 | 2.000 | 0.518 | 137.338 | -9.338 | **NO-FIT** |
| 4 | `Ring112_15x+cp3_f16` | 1.5x | 114.854 | 5.757 | 2.000 | 0.518 | 126.129 | +1.871 | FIT |
| 4 | `Ring112_15x+cp3_f16` | 1.0x | 113.925 | 5.757 | 2.000 | 0.518 | 125.199 | +2.801 | FIT |
| 4 | `S6_1x+cp3_fp8s_unverified` | 1.0x | 80.456 | 3.293 | 2.000 | 0.518 | 89.266 | +38.734 | QUARANTINED |

With `0 MiB` frag cushion (`2 MiB * (5 + C)` arena alignment only), `Ring112_15x + replicated_f16` still fails at `131K C=4` (`-0.433 GiB`), `262K C=2` (`-0.347 GiB`), and `262K C=4` (`-8.838 GiB`). Note also that `S6_1x` keeps exact `lanetree-297` parity (`0/6144` diffs) while `Ring112_15x` requires Contract C (`blk32` binary-tree reduction).

## 3. `LH391` Lossless Reduction Resolution & `32 MiB` MALL Cliff

### A. Can bit-exact ascending softmax run across 3 `CP3` ranks without moving raw KV?

`observed.hpp:2089-2141` runs a single-pass left-to-right online softmax over ascending selected cell IDs (`max_s`, `ms = exp(old_m - max_s)`, `vs = exp(s - max_s)`, `acc[d] = fmaf(v[d], vs, acc[d])`, `sum_e = fmaf(sum_e, ms, vs)`).

- **Option 2b (parallel FlashDecoding `(O, m, l)` merge in fixed `0 -> 1 -> 2` order): NO.** Cannot reproduce ascending left-fold FP32 rounding without carrying intermediate rounding bits. On the `LH391` witness (`s = [0, 0, 0]`, `v = [1.0, 2^-24, 2^-24]`), unnormalized `acc[0]` yields `0x3f800001` vs sequential `0x3f800000`. Across `1,000` deterministic randomized `libm fmaf/expf` trials (`HD=8, K=48`, including tied scores, steep max shifts, and empty middle shard), Option 2b diverges bitwise on **`1,000 / 1,000` trials** (max abs diff `5.96e-07`, max ULP `3,413` due to near-zero cancellation). It is deterministic across arrival orders and exact in R, so it is valid only if the cluster's reference contract is redefined to FlashDecoding `((r0 + r1) + r2)`.
- **Option 2c (contiguous `CP3` cell partition `[0..n0), [n0..n1), [n1..n2)` + parallel `idxK` + exact `top-2048` merge + serial 2-hop `r0 -> r1 -> r2` online-softmax state handoff): YES.** Passing `(have, m[32], l[32], acc[32, 256])` (`132,096 B` payload / `134,822 B` L1 per hop at `M4`, zero raw KV cells moved!) lets rank 1 resume the exact ascending left-fold from rank 0's rounded state, and rank 2 resume from rank 1's state. Result: **`0x3f800000 == 0x3f800000`** on the witness and **`0 / 1,000` diffs** across all randomized trials.
- **Comparison table (`M4`, `12L` trunk, `F16` KV/idxK):**

| Option | Bit-exact vs `observed.hpp`? | `KV+idxK+meta` RAM vs `CP3` (`131K` / `262K`, `C=1`) | `idxK` scan/rank (`131,328`, `12L`) | Cluster L1 wire/L (`M4`) | Extra serial hops/L | Raw KV shipped? |
| :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| Option 1: Replicated `F16` KV | YES (`0-ULP`) | `+1.395 GiB` / `+2.794 GiB` | `384.75 MiB` (overflows MALL) | `0 B` | `0` | No |
| Option 2b: `CP3` Parallel FD merge | NO (`1,000/1,000` differ, max abs `5.96e-07`) | baseline (`1.0x`) | `128.25 MiB` (fits MALL) | `1,477,812 B` | `1` (parallel) | No |
| **Option 2c: `CP3` Contiguous Serial Chain** | **YES (`0/1,000` differ)** | **baseline (`1.0x`)** | **`128.25 MiB` (fits MALL)** | **`1,205,956 B`** | **`2` (`r0->r1->r2`) + bcast** | **No** |

Wire note: `raw KV` worst-case disjoint `F16` payload at `M4` is `8,388,608 B/L` (`63.5x` larger than one `132,096 B` `(O, m, l)` hop). In `Option 2c`, `idxK` stays 100% parallel across all 3 ranks; only the sparse `top-2048` MQA step chains `r0 -> r1 -> r2`. Break-even RTT rule vs Option 1 at `212 GB/s`: `2 * hop_us < (2/3) * idxK_scan_us`, so `hop_us < ~16.8 us` at `131K` (`~33.6 us` at `262K`) on E810 (`< 5 us`/hop fits with >3x margin).

Caveat on Option 2c KV skew: `idxK` scan stays balanced (`43,776/43,776/43,776` at `131,328`, `1.00000x`), while adversarial `top-2048` cells can all land on rank 0 (`1.40x` total `idx+KV` skew at `M4` disjoint `F16`, as bounded in `LH391`).

### B. Exact `32 MiB` (`524,288` x `64 B` lines) MALL thrashing cliff

| Case (`1L idxK`) | `n_kv` | Cells/rank | Bytes/rank | MiB/rank | % of `32 MiB` | Overflow (B) | Cyclic 4-pass LRU hit rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `replicated_1L_idxK_f16` | `131,072` | `131,072` | `33,554,432` | `32.0000` | `100.00%` | `0` | `0.750` (fits only alone) |
| `replicated_1L_idxK_f16` | `131,328` | `131,328` | `33,619,968` | `32.0625` | `100.20%` | `65,536` | **`0.000` (cliff)** |
| `cp3_1L_idxK_f16` | `131,072` | `43,691` | `11,184,896` | `10.6667` | `33.33%` | `0` | `0.750` |
| `cp3_1L_idxK_f16` | `131,328` | `43,776` | `11,206,656` | `10.6875` | `33.40%` | `0` | **`0.750`** |
| `replicated_1L_idxK_f16` | `139,264` | `139,264` | `35,651,584` | `34.0000` | `106.25%` | `2,097,152` | `0.000` |
| `cp3_1L_idxK_f16` | `139,264` | `46,422` | `11,884,032` | `11.3335` | `35.42%` | `0` | `0.750` |
| `replicated_1L_idxK_f16` | `262,400` | `262,400` | `67,174,400` | `64.0625` | `200.20%` | `33,619,968` | `0.000` |
| `cp3_1L_idxK_f16` | `262,400` | `87,467` | `22,391,552` | `21.3542` | `66.73%` | `0` | **`0.750`** |
| `replicated_1L_idxK_f32` | `131,328` | `131,328` | `67,239,936` | `64.1250` | `200.39%` | `33,685,504` | `0.000` |
| `cp3_1L_idxK_f32` | `131,328` | `43,776` | `22,413,312` | `21.3750` | `66.80%` | `0` | `0.750` |
| `replicated_1L_idxK_fp8s_unver` | `131,328` | `131,328` | `17,335,296` | `16.5322` | `51.66%` | `0` | `0.750` (quarantined) |

Note: across a full 52-block pass, intervening `GDP` layers stream `377 MB` of weights each, so inter-layer `MALL` reuse of `idxK` is `0.000` regardless; this cliff hits **intra-layer** multi-pass or unfused `4 x M1` reads.

## 4. Ready-to-Run Dev Cross-Compile & ISA Audit Commands (`gfx1151`)

Verified against installed `rocm-hip-devel-7.2.2-4.fc45.x86_64` (`HIP 7.2.53211-9999`, `clang 22.0.0.rocm`), `eval7/qualify-kernels.sh`, `kernels/runtime/CMakeLists.txt`, `kernels/tests/audit_isa.py`, and proven empty-`build.log` cross-builds (`bf-b/cross.sh`, `w2-a/cross.sh`, `w2-b/cross.sh`).

**Flag correction caught during inspection:** `LD318`'s header comment wrote `-mwavefrontsize64=false`, which is unverified on ROCm 7.2; `bf-b/cross.sh`, `w2-a/cross.sh`, and `w2-b/cross.sh` prove **`-mno-wavefrontsize64 -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee`** compiles cleanly (note `-Xclang` is required; `bf-a/build.log` failed without it). Neither kit uses `assert()`, so `-DNDEBUG` is safe.

Run on the **dev build host only** (never on a compute node; `hipcc` was NOT run by this task):

```bash
set -euo pipefail
umask 077
export PATH="/usr/lib64/rocm/llvm/bin:$PATH"
export HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1

# Set these three paths to the read-only kit dirs and a checkout with kernels/tests/audit_isa.py
: "${LD318_DIR:?path to ld318-kit}"
: "${LD320_DIR:?path to ld320-kit}"
: "${AUDIT_ISA:?path to kernels/tests/audit_isa.py}"
OUT="$(mktemp -d)"

HIP_FLAGS=(
  -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror
  -ffp-contract=off -fno-fast-math
  -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee
  -mno-wavefrontsize64 --offload-arch=gfx1151
  -ffile-prefix-map="$HOME=/build" -fmacro-prefix-map="$HOME=/build"
)

# 1. Cross-build LD318 (BF16 dense M=4 probe) and save device assembly
(cd "$OUT" && mkdir ld318 && cd ld318 && \
  /usr/bin/hipcc "${HIP_FLAGS[@]}" -I"$LD318_DIR" -save-temps \
    "$LD318_DIR/bf16_dense_probe.hip" -lamdhip64 -o bf16_dense_probe)

# 2. Cross-build LD320 (MXFP4 routed M1x4 vs M4 bench) and save device assembly
(cd "$OUT" && mkdir ld320 && cd ld320 && \
  /usr/bin/hipcc "${HIP_FLAGS[@]}" -I"$LD320_DIR" -save-temps \
    "$LD320_DIR/flash_ld320_bench.hip" -lamdhip64 -o flash_ld320_bench)

# 3. Standard repo ISA audit: wave32, 0 VGPR/SGPR spills, 0 scratch, 0 dynamic stack, 0 FP64
python3 -IB "$AUDIT_ISA" -v gfx1151 "$OUT/ld318/bf16_dense_probe" | tee "$OUT/ld318/audit.log"
python3 -IB "$AUDIT_ISA" -v gfx1151 "$OUT/ld320/flash_ld320_bench" | tee "$OUT/ld320/audit.log"

# 4. Extra LD318 / LD320 strict-arithmetic & spill checks on saved gfx1151 .s files
LD318_S="$(echo "$OUT"/ld318/*-gfx1151.s)"
LD320_S="$(echo "$OUT"/ld320/*-gfx1151.s)"
echo "=== LD318 forbidden contraction/spill/FP64 scan (expect 0 hits) ==="
grep -nE '\b(v_mac_f32|v_fma_mix|scratch_|_f64\b|global_load_.*f64)' "$LD318_S" || echo "CLEAN"
echo "=== LD318 expected strict ops & IEEE denorm metadata ==="
grep -cE '\bv_fma_f32\b|\bv_add_f32_dpp\b|\bds_store_b128\b|\bds_load_u16\b|\bglobal_load_b128\b' "$LD318_S"
grep -nE 'amdhsa_float_denorm_mode_32|amdhsa_wavefront_size|amdhsa_group_segment_fixed_size|amdhsa_private_segment_fixed_size|amdhsa_next_free_vgpr' "$LD318_S"
echo "=== LD320 forbidden contraction/spill/FP64 scan (expect 0 hits) ==="
grep -nE '\b(v_mac_f32|v_fma_mix|scratch_|_f64\b)' "$LD320_S" || echo "CLEAN"
grep -nE 'amdhsa_float_denorm_mode_32|amdhsa_wavefront_size|amdhsa_group_segment_fixed_size|amdhsa_private_segment_fixed_size|amdhsa_next_free_vgpr' "$LD320_S"
```

If `LD318` or `LD320` emits a benign `-Wunused-parameter` under `-Werror`, inspect and fix the header or drop `-Werror` only for diagnostic inspection, never before Stage 1 deploy gating. Note also that `llvm-readelf -n` and `llvm-objdump -d --mcpu=gfx1151` are invoked automatically by `audit_isa.py`.

## 5. First Hardware Disproof Run Order (Lead-Only, Post-Review Gate)

1. **`LD318` correctness & occupancy (`bf16_dense_probe`):** Run on 1 `gfx1151` node. Disproof: any nonzero diff/err, `PROBE_WITNESS tree` != `0x3f80000f`, `subnormal` != `0x00000001`, or `audit_isa.py` reporting spills/scratch/`v_mac_f32`/`v_fma_mix`. Confirm `Vec128Lds` vs `DirectU16` wall time and `M4` vs `4xM1` byte/time ratio on `5632x5632`.
2. **`LD320` routed check-only + A/B timing (`flash_ld320_bench`):** Run `--check-only` for ranks `0, 1, 2`; then `--rank 0 --experts 25|36|40 --warmup 2 --reps 8 --flush-mb 96` (and `--flush-mb 0` warm), plus `--rank 2 --experts 36`. Disproof: any FNV mismatch vs `group-310` pins (`c3c11cada1e30fcc`, `3de993692c7b2c97`, `6e54f7daec26cf68`), or event median ratio `m1x4/m4 <= 1.0` on `U=25`/`36` (which disproves grouped owner-CTA).
3. **`LH390` shifted-left MTP chronology:** Run `N=1` (`[BOS]`) and `N=2048` plus one 4-row verify across `k=0,1,2,3` and a tool-stop marker `m` at draft `j=1`. Disproof: `>0` extra Target rows needed for `Hv[k]`, or `n_kv=2048` triggering sparse scoring under shifted-left, or `Q8_0` activation quant matching F32 logits on real latent vectors.
4. **`LH391` `131,328` MALL cliff & `CP3` Option 2c vs Option 1:** Measure anonymous `(pinned_n_kv, u_kv_m4, accept_k, mall_hit_rate_idx, dram_us, hop_us)` over `100` `M4` rounds at `pos = 131,072` (`kv_cap >= 131,328`). Disproof: reject `1x` `MALL` caching if `mall_hit_rate_idx < 0.05`; choose Option 1 over Option 2c if measured `2 * hop_us >= (2/3) * idxK_scan_us` and memory headroom suffices (`S6_1x` fits up to `262K C=4` replicated!).
5. **Memory-floor telemetry (live 3-node check):** Confirm `MemAvailable >= 3 GiB` on every rank under peak prefill chunk + vision gather arena (recall `target-4.log` showed rank 0 already at `3.157 GiB` under existing cluster services). Never enable `FP8+s` KV/idxK until target GGUF ships finite `k_cache_s`/`v_cache_s` scales.

## 6. Repro & Verification

```bash
prlimit --as=536870912 --core=0 --cpu=90 -- nice -n 19 taskset -c 9 python3 -IB work/flash-3rank-ledger/test_ledger.py
prlimit --as=536870912 --core=0 --cpu=90 -- nice -n 19 taskset -c 9 python3 -IB work/flash-3rank-ledger/ledger.py --tables --frag-mib 512
```

- Tests: `12/12 PASS` (including `0 B` residual reconciliation across all 4 kits, `LH391` double-count check, `LD320` arena check, `36`-row exact byte-conservation invariant, `32 MiB` MALL cliff, `1,000`-trial `libm fmaf/expf` softmax comparison, negative controls for `kv_cap` overflow / unverified `fp8+s` / invalid `C`, and `3/3` mutation kills).
- Not verified: `hipcc` compilation of `LD318`/`LD320`, GPU execution, real GGUF tensor headers, real `U_kv`/`k` histograms, and RDMA link latency.

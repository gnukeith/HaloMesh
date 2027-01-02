# LN-AUD-A43: Independent audit of the operator A43 (`a43-decode-multistream-roofline-audit`)

**Verdict: `APPROVE WITH CAVEATS`**

the operator A43's audit script is reproducible byte-for-byte, passes all 11 unit tests, and gets the big-picture conclusion right: wide speculative verification at `S=8` is dominated by routed MoE expert DRAM traffic, so trimming unproductive verification rows beats launch micro-tuning, and neither `300 solo` nor `320 aggregate` (`40/stream` at `S=8`) is achieved or proved on current three-node hardware.

However, the audit cannot get a clean `APPROVE` because of three verified defects that materially distort its quantitative numbers and miss direct diagnostic evidence already sitting in the archived runs:

1. **Blocking-grade fixed-weight bug and internal contradiction (`matrices()` and `launches()`):** A43 models all 160 text attention projections (`wq_a`, `wkv`, `wq_b`, `wo_b`) as FP8 (`1.001 B/param`) instead of the actual deployed 1214 BF16/HMZ3 (`zip3`) checkpoint (`shard_model.py:1375` sets `wo_a_fp8=True, other_fp8=False`), contradicting A43's own `threshold()` formula on line 83 (`14,505,089,344 B`). This undercounts fixed non-routed target weights by `-1.488 GB/rank` (`-6.106 ms/step` logical) or `-0.638 GB/rank` (`-2.618 ms/step` at `~1.53 B/param` HMZ3), miscounts `V16_PAIR_QKV=1` launches at `M <= 16`, and invalidates two headline claims (`F` solo hitting `100.05 tok/s` and `D` shared-6 hitting `314.59 tok/s`).
2. **Routed expert `17/32` logical payload vs. deployed `HMU2` (`-4.41%`):** A43 charges `6,266,880 B` per local expert (`17/32` B/param), whereas the deployed `deepseek-v41-1214-zip3-u2` checkpoint reads 2-bit packed `HMU2` scales directly on GPU (`loader.cpp:1138-1174`, `packed.hpp:53-63`), costing `5,990,400 B` (zero-exception floor) to `5,990,850 B` (`PERF_LEDGER.md:148` deployed average). At `S=8, M=40` uniform routing, A43 overstates routed reads by `+8.135 ms` (`184.684 ms` vs. `176.549 ms`), partially canceling its fixed-weight undercount at `S=8` while leaving `S=1` too optimistic.
3. **Incomplete diagnosis of both greedy divergence and solo/`S=8` speed gaps:** A43 flagged 28/28 steady greedy mismatches without checking `stock-b8-steady-logs/fw1-trace.jsonl`, within-arm `S=2/4/8` self-consistency, or cross-build solo SHA identity, and ignored `itl_p50_ms` and `itl_p95_ms` in the archived JSONs. Checking those files proves:
   - The 28/28 steady divergence is driven by `M`-dependent FP32 reduction non-associativity and concurrent arrival-order jitter (every arm, including `stock-b8` with `HIP_GRAPHS=0`, diverges from itself on identical `Stream #0` prompts across `S=2/4/8`, while all 6 `DSpine2` solo runs and all 3 `DFly2` solo runs are 100% bit-exact within their own `M`).
   - The 2x solo prose gap (`39.58` vs. `20.01 tok/s`) is overwhelmingly DFly2's low prose acceptance (`itl_p50_ms = 88.97 ms`, meaning `<2` emitted tokens/step, `a ≈ 1.78` vs. DSpine2 `p50 = 0.02 ms`, `a ≈ 4.1`), and the `S=8` prose near-tie (`D8 68.60` vs. `F 68.55` vs. `D3 64.52`) happened because `F` ran plain `M=8` (`SPEC_MAX_ACTIVE=3`, `p50 = 94.9 ms`), beating `D3`'s plain `M=8` (`p50 = 98.4 ms`) by `~3.5 ms/step` since `D3` still executes `8x dspine2_save_predecessor` (16 RDMA AllReduces) on every plain `M=8` step (`forward.cpp:3262-3270`).

---

## Scope and Freshness Check

- **Audited targets (read-only):**
  - [REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a43-decode-multistream-roofline-audit/REPORT.md)
  - [decode_roofline_audit.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a43-decode-multistream-roofline-audit/decode_roofline_audit.py)
  - [test_decode_roofline_audit.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a43-decode-multistream-roofline-audit/test_decode_roofline_audit.py)
- **Cross-checked source trees (read-only):** `cand-c-v4b-cross`, `spellbreak-a30b-cross`, `spellbreak-c-v2-cross`, [rdma_traffic_audit.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a39-rdma-wire-overlap-audit/rdma_traffic_audit.py), [PERF_LEDGER.md](/workspace/HaloMesh-dfly2-fast/PERF_LEDGER.md), [THEORY.md](/workspace/HaloMesh-dfly2-fast/THEORY.md), and Wave 3/4/5 archived logs and JSONs under `research128/hw-runs/`.
- **Freshness note:** `cluster-ab-wave5-20261230` ran at 04:00-04:29 UTC concurrently with A43's completion (04:24 UTC). A43's pinned Wave 3/4 input fingerprint (`9732bf81...`) and A39's 15 source pins remain intact. Wave 5 (`K=6` and `K=8` steady runs on `cand-c-v6`) is cited separately below as independent corroborating silicon evidence, not as a fault in A43's pinned scope.
- **Containment:** All commands ran read-only on CPU 4 (`taskset -c 4 env PYTHONDONTWRITEBYTECODE=1 python3 -B`). Zero builds, zero GPU/SSH/cluster calls, zero edits outside `work/audit-a43-a/REPORT.md`.

---

## 1. Reproduction and Test Audit

### Exact CPU-4 Verification Results

| Check | Command (CPU 4, `PYTHONDONTWRITEBYTECODE=1`) | Result |
|---|---|---|
| Unit tests | `python3 -B -m unittest -v` | **PASS** (11/11 tests in `0.486s`, exit `0`) |
| Script stdout vs. `REPORT.md` appendix | `decode_roofline_audit.py` vs. text after `<!-- A43 tables -->\n` | **EXACT MATCH** (`53,456` bytes, `638` lines) |
| Input & A39 SHA-256 guards | `fingerprint()` + A39 `PINS` | **PASS** (no drift on any pinned source or trace) |
| Prose numbers vs. tables | Independent check of all 14 headline prose figures in lines 1-95 | **EXACT MATCH** (`0.05`, `179.471`, `184.684`, `116.55`, `76.563`, `61.374`, `100.05`, `2.53x/5.00x`, `4.66x/4.67x`, `0.39767/0.46391/0.48080`, `62.287`, `8.36%`, `3.289`, `0.144`) |

### Test-Suite Quality Critique (`test_decode_roofline_audit.py`)

The 11 unit tests check boundary validation, A39 wire parity, union monotonicity, rank split sums, negative controls, and exact appendix formatting. However, they pass the "two-edit check" only against A43's *internal* assumptions, not against ground-truth model geometry:
- `test_rank_balance` ([test_decode_roofline_audit.py:56-62](/workspace/HaloMesh-DSpine-study-20261228/lab/a43-decode-multistream-roofline-audit/test_decode_roofline_audit.py:56)) asserts `a.EXPERT == 6266880` (unpacked `17/32`) and never checks `matrices()` against `shard_model.py` dtypes or against `threshold()`'s own `14,505,089,344` fixed-trunk constant.
- No test cross-checks `a.launches()` against the actual `paired` BF16/ZIP3 branch in `forward.cpp:945`.

---

## 2. Active Weight Bytes & Routed Expert Math Audit

### 2.1 Routed Expert Size (`U2` vs. Logical `17/32`)

Cross-checked directly against [runtime_internal.hpp:36-51](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/runtime_internal.hpp:36), [loader.cpp:485-496](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/loader.cpp:485), [loader.cpp:1138-1174](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/loader.cpp:1138), [packed.hpp:53-63](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/hip/packed.hpp:53), and [linear.hip:40-62](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/hip/linear.hip:40):

- **Exact TP=3 geometry:** `kHidden = 5120`, `kMoeInter = 2304`, `kExperts = 384`, `kLayers = 40`. `split32_extents(2304)` in [math.cpp:19-21](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/math.cpp:19) yields exact `(768, 768, 768)` per rank.
- **Three matrices per local expert:** `w1` (`768 x 5120`), `w3` (`768 x 5120`), `w2` (`5120 x 768`) -> `P = 3 * 5120 * 768 = 11,796,480` parameters.
- **FP4 packed weights:** `P / 2 = 5,898,240 B` (`16/32` B/param), stored raw in `I8` (`2` nibbles/byte).
- **Scales (where A43 diverges from deployed `zip3-u2`):**
  - Unpacked E8M0 logical scales: `3 * (768 * 5120 / 32) = 368,640 B` (`1/32` B/param) -> total `6,266,880 B` (what A43 uses).
  - Deployed `HMU2` (`scales2_view` in `loader.cpp:1138-1174`): bound directly to GPU memory without unpacking (`tensor_side_bytes` returns `0` at `loader.cpp:1371`). Each matrix stores `words = (logical + 15) / 16` `uint32_t` words = `logical / 4` bytes = `30,720 B` (`92,160 B` per expert) of 2-bit LUT codes, plus optional sparse exception tables (`pages*4 + records*8 + values`).
  - **Zero-exception physical floor:** `5,898,240 + 92,160 = 5,990,400 B` (`16.25/32` B/param, **`-4.412%`** vs. A43).
  - **Real deployed checkpoint average** ([PERF_LEDGER.md:148](/workspace/HaloMesh-dfly2-fast/PERF_LEDGER.md:148), `0.239634 GB / 40` layers): **`5,990,850 B`** (`16.251/32` B/param, **`-4.405%`** vs. A43, only `450 B` exception overhead per expert).

**Impact on A43's `S=8, M=40` routed-weight headline:**
- Uniform routing `E[U] = 384 * (1 - (63/64)^40) = 179.47126` distinct experts/layer (exact).
- A43 logical (`6,266,880 B`): `40 * 179.47126 * 6,266,880 / 243,600,000 = 184.684 ms`.
- Real deployed `zip3-u2` (`5,990,850 B`): `40 * 179.47126 * 5,990,850 / 243,600,000 = 176.549 ms` (**`-8.135 ms`** lower than A43).
- Note on drafters: `DSpine2` (`dspine2-b8-zip3-u2`) uses `experts_u2` (`loader.cpp:365-377`), so A43 also overstates DSpine2 routed draft bytes by `+4.41%`. `DFly2` (`dfly2-spellbreak-v2e-zip3`) does **not** use `U2` (`spellbreak-a30b` `spec.cpp:735` calls unpacked `hm_moe_decode_dedup`), so `6,266,880 B` is exact for DFly2's 3-layer drafter experts.

### 2.2 Fixed Non-Routed Target Weights: Verified `matrices()` Bug & Self-Contradiction

In [decode_roofline_audit.py:125-138](/workspace/HaloMesh-DSpine-study-20261228/lab/a43-decode-multistream-roofline-audit/decode_roofline_audit.py:125), A43 computes:
- `QKV = fp8(40*(1280+512)*D + groups(r)*4096*1280)`
- `O = fp8(groups(r)*1024*(4096+D))`

That assumes **all 160 text attention projections (`wq_a`, `wkv`, `wq_b`, `wo_b`) are FP8**. Primary source evidence proves this is **false** for the deployed `deepseek-v41-1214-zip3-u2` model:
- [shard_model.py:1370-1378](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/ops/shard_model.py:1370) hardcodes `add_attention(..., wo_a_fp8=True, other_fp8=False)` for all 40 text layers. Only `wo_a`, `shared_experts`, `indexer.wq_b`, and `engram.wkv` are `F8_E4M3`.
- [THEORY.md:54](/workspace/HaloMesh-dfly2-fast/THEORY.md:54) and [PERF_LEDGER.md:72,285-288,313](/workspace/HaloMesh-dfly2-fast/PERF_LEDGER.md:72) independently confirm all 160 attention tensors are BF16 / `HMZ3` (`zip3`) (`zip3_pair` on `wq_a+wkv`, `zip3_rows_sm_nt` on `wo_b`).
- **Self-contradiction inside A43:** `threshold(s)` at [decode_roofline_audit.py:83](/workspace/HaloMesh-DSpine-study-20261228/lab/a43-decode-multistream-roofline-audit/decode_roofline_audit.py:83) uses `14,505,089,344 B` across 3 ranks (`4.835 GB/rank`, matching [dspine2.cpp:446](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/dspine2.cpp:446) and our exact 3-rank sum of the real BF16-attention trunk `14,501,259,264 B` excluding 1D norms/biases). Yet `matrices()` charges only `3.355 GB` on slowest rank `r=1`.

| Fixed Non-Routed Target Weights (Slowest Rank `r=1`, `groups=107`, 16K/409.6K) | Bytes | GB | Time @ `243.6 GB/s` | Delta vs. A43 |
|---|---:|---:|---:|---:|
| **A43 (`matrices()`, all-FP8 attention)** | `3,354,728,448` | `3.355` | `13.771 ms` | baseline |
| **Real 1214 deployed `HMZ3` (`~1.53 B/param` on BF16 linear weights)** | `3,992,381,112` | `3.992` | `16.389 ms` | **`+637.7 MB` (`+2.618 ms`)** |
| **Real 1214 logical (`BF16` attn + `FP8` `wo_a`/shared/Engram/idxQ)** | `4,842,252,288` | `4.842` | `19.878 ms` | **`+1,487.5 MB` (`+6.106 ms`)** |

**Secondary bug caused by the FP8 assumption in `launches()` ([decode_roofline_audit.py:400](/workspace/HaloMesh-DSpine-study-20261228/lab/a43-decode-multistream-roofline-audit/decode_roofline_audit.py:400)):**
A43 hardcoded `front = 5 if tier else 7  # unpaired FP8 projections` and claimed in prose that `V16_PAIR_QKV=1` is skipped. In [forward.cpp:945-961](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:945), `paired` requires replicated BF16 with matching `is_zip3`, which **is true** for all `M <= 16` on the real 1214 model. That removes 40 separate `wkv` launches on both `Tier on` and `Tier off` and activates `qnorm_and_pack_window` on `Tier on`.

### 2.3 Verification of Other Formulas in `decode_roofline_audit.py`

- **`persistent(s, m)` and `threshold(s)`:** Verified exact against [dspine2.cpp:441-465](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/dspine2.cpp:441) (`0.0` to `1.2e-15` float diff).
- **`kv()` (`window`, `latent`, `index`, `mla`, `score`):** Verified exact against [halomesh_kernels.h:262](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/include/halomesh_kernels.h:262) (`HM_WINDOW_BYTES = 528`), [THEORY.md:33](/workspace/HaloMesh-dfly2-fast/THEORY.md:33) (`288 B` latent, `68 B` index key), [forward.cpp:794-815](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:794), and [dist_index.hpp:23-26](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/dist_index.hpp:23). (Minor boundary note: `kv()` checks `end >= 65536` for all 4 dense index layers; in reality layer 20 has `cr=1` so it distributes starting at `32,768`, though A43's three grid lengths `1024, 16384, 409600` avoid that interval.)
- **`draft_cost()` (`D` and `F`) and `save_ms`:** Verified against [dspine2.cpp:169-240,1049-1110,1570-1710](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/dspine2.cpp:169), [spellbreak-a30b/spec.cpp:697-889](/workspace/HaloMesh-DSpine-study-20261228/research128/spellbreak-a30b-cross/src/kernels/runtime/src/spec.cpp:697), and [spellbreak-a30b/runtime_ops.hip:3394-3431](/workspace/HaloMesh-DSpine-study-20261228/research128/spellbreak-a30b-cross/src/kernels/runtime/src/runtime_ops.hip:3394). A43 accurately captured DFly2's split `dfly_project` (left half `h` once + right half `embed` `k` times) and repeated `5x` `hidden_correction` reads (`~160 MB > 32 MiB MALL`, so it genuinely thrashes MALL). On DSpine2, A43 conservatively bills `tail_down_proj` (`16.9 MiB < 32 MiB MALL`, explicitly loaded with `linear_bf16_to_f32_cached` at `dspine2.cpp:1665`) at cold DRAM speed (`~0.4 ms` conservative margin) and bills `HMZ3` draft tensors as unpacked BF16.

---

## 3. Audit of the "Greedy Outputs Differed on All 28 Matched Steady Prompts" Finding

### What Is Confirmed True

1. **Zero temperature, identical prompts:** [bench_3node_steady.py:61](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/bench_3node_steady.py:61) sends `temperature=0.0` with arm-independent prompts. Every steady trace record in `fw1-trace.jsonl` confirms `sampling = {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": null}` and byte-identical `prompt_token_ids`.
2. **All 28 matched steady prompts differ across every arm pair:** Not only do `D3 vs D8` (28/28) and `D8 vs F` (28/28) diverge, so do `D3 vs Stock` (28/28), `Stock vs D8` (28/28), `D3 vs F` (28/28), `Stock vs F` (28/28), and `D8 vs V5_k8` (28/28). Solo `D vs F` diverges on 4/4 greedy cases at zero-based token indices `53, 6, 21, 41`.

### Root-Cause Evidence A43 Missed: Batch-Size (`M`) FP32 Non-Associativity + Arrival-Order Jitter

A43 framed the 28/28 mismatch as an unresolved mystery ("does not identify the faulty arm"). Four direct checks in the archived files show what is actually happening:

1. **100% bit-exact solo determinism across builds at fixed `M`:**
   - **All 6 archived `DSpine2` (`M=9`) runs across 5 distinct builds** (`stock-b8`, `cand-b-v3`, `cand-c-v4-v3c`, `cand-c-v4b`, `cand-c-v5-bm128`, `cand-c-v6-engram-ag`) produce identical SHA-256 digests on both short solo prompts (`short_solo_prose_greedy = 2733d37ca3af`, `short_solo_edit_greedy = 60db5c6aa02c`), and `v4b/v5/v6` match 100% bit-exact on all 4 solo greedy cases including `400k_cold` (`9b39541176a7`) and `400k_tool` (`0f3301b184d8`).
   - **All 3 archived `DFly2` (`M=6`) runs** (`spellbreak-base`, `spellbreak-a30`, `spellbreak-a30b`) produce identical SHA-256 digests (`short_solo_prose_greedy = 8154910f868f`, `short_solo_edit_greedy = 69d9291ef514`), and `spellbreak-base` + `spellbreak-a30b` match on `400k_cold` (`a9c617e61b8d`).
2. **Every arm (including `stock-b8` with `HIP_GRAPHS=0`) diverges from itself across `S=2`, `S=4`, and `S=8` on the exact same prompt (`Stream #0`):**

| Arm | `Stream #0` prose (`S2 vs S4` / `S2 vs S8` / `S4 vs S8` first diff idx) | `Stream #0` edit (`S2 vs S4` / `S2 vs S8` / `S4 vs S8` first diff idx) |
|---|---|---|
| `D3_max3` (`cand-c-v4b`) | `59 / 59 / 102` | `102 / 55 / 55` |
| `D8_max8` (`cand-c-v4b`) | **`20 / 20 / 157`** | `42 / 42 / 332` |
| `Stock3` (`stock-b8`, `HIP_GRAPHS=0`) | **`59 / 20 / 20`** | `66 / 66 / 163` |
| `F_a30b` (`spellbreak-a30b`) | **`20 / 20 / 42`** | `15 / 158 / 15` |
| `V5_k8` (`cand-c-v5-v3d`) | `44 / 68 / 44` | `42 / 42 / 55` |

3. **Divergence points are coherent 1-ULP near-ties, not corrupted outputs:**
   - At token 20 of `prose_steady` `Stream #0` (`"...in Rust."`), `D3`, `Stock`, and `V5k8` emit `" Let me design this carefully."` (`4480`) while `D8` and `F` emit `" This is a substantial systems programming task."` (`1162`). Even the same binary flips between those two continuations across `S=2/4/8`.
   - At token 41 of `400k_tool` solo, `D` emits `"."` (`16`) vs. `F` emitting `"?"` (`33`), followed immediately by the exact same next three tokens (`[21017, 15490, 4087]` = `" Need infer final"`).
4. **Exact source-code mechanism (`M`-dependent FP32 reduction order):**
   - [dense.hip:213-219,701](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/hip/dense.hip:213): raw BF16 matrices use `sum_wave` ([wave.hpp:48-57](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/hip/wave.hpp:48)) for `M <= 8` (`F` solo `M=6`), switch to `__shfl_xor` for `M = 9..16` (`D` solo `M=9`), and switch to BF16 WMMA (`dense_tile<16>` / `prefill`) for `M > 16` (`S=4/8` or mixed prefill+decode).
   - [linear.hip:2376-2474,2536-2690](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/hip/linear.hip:2376): `dedup_moe` changes schedule/tile splits across `M=1`, `2..4`, `5..8` (`F` solo `M=6`), `9..16` (`D` solo `M=9`), `17..32`, `33..64`, and `>= 65` (`grouped` WMMA); `grouped_fp8_rows` changes `shuffle`/`Columns` across `M=6, 8, 9, 16` and switches to FP8 WMMA (`grouped_fp8_tile`) at `M > 16`.
   - [attention.hip:395](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/hip/attention.hip:395) switches from `attention_heads` to `launch_attention_prefill` at `M > 16 && width >= 256`; `runtime_ops.hip` switches HC projection across `M <= 8`, `9..64`, and `> 64`.
   - Even on `prose_steady_s2` (`D3 vs D8`, where both have `active=2 <= 3`), `ThreadPoolExecutor` arrival order flipped (`D3`: Stream #1 TTFT `348 ms`, Stream #0 `993 ms`; `D8`: Stream #0 `404 ms`, Stream #1 `1097 ms`), changing the per-step batch width `M` (including mixed prefill+decode steps).
   - Both [THEORY.md:80](/workspace/HaloMesh-dfly2-fast/THEORY.md:80) (*"a variable verification width changed greedy output"*) and [PERF_LEDGER.md:112](/workspace/HaloMesh-dfly2-fast/PERF_LEDGER.md:112) (*"coherent 1-ULP tie-break shifts due to V15's M=17..48 grouped_fp8_gemm / k_hc_proj_rows<2> reduction order"*) already documented this exact mechanism.

**Plain conclusion:** The 28/28 steady divergence is **batch-size/verification-width (`M`) FP32 non-associativity plus concurrent arrival-order jitter**, not different prompts, nonzero temperature, or nondeterministic memory corruption. That said, A43 is still right on one strict gate: to rule out a real bug between `cand-c-v4b` (`TIER1_FUSIONS=1`) and `spellbreak-a30b` (`TIER1_FUSIONS=0`), run one quick `M=1` no-spec (`SPEC_ENABLED=0`) parity check at identical `M` before promoting any change.

---

## 4. Roofline Ceiling, Missing Diagnostics & Top-5 Lossless Lever Audit

### 4.1 Corrected Real-1214 (`ZIP3-U2` and Logical) Roofline vs. A43

Recomputing A43's key `1K` scenarios with the real 1214 fixed weights (`shard_model.py:1375`) and `HMU2` routed experts (`5,990,850 B`) changes the `S=1` and `S=8` numbers in opposite directions:

| Scenario (`1K`, full commits unless plain) | A43 (FP8 attn + `17/32`) | Real 1214 Logical (`BF16` attn + `17/32`) | Real 1214 Deployed `ZIP3-U2` (`1.53` ZIP3 + `U2`) | Audit Impact |
|---|---:|---:|---:|---|
| `D` `S=1, M=1` plain (RXE / HW) | `47.22 / 47.92` (`19.91 ms` tgt) | `36.65 / 37.07` (`26.02 ms` tgt) | **`42.51 / 43.08`** (`22.26 ms` tgt) | A43 overstates plain solo floor by `+11%` (vs. ZIP3) to `+29%` (vs. logical) |
| `D` `S=1, M=9` uniform `a=9` (RXE / HW) | `117.55 / 120.56` (`76.56 ms`) | `108.87 / 111.44` (`82.67 ms`) | **`117.06 / 120.04`** (`76.88 ms`) | Errors nearly cancel at `M=9` (`+2.62` fixed vs. `-2.30` U2) |
| **`D` `S=1, M=9` `shared-6` `a=9` (RXE / HW)** | `294.90 / 314.59` (`28.61 ms` HW) | `245.73 / 259.25` (`34.72 ms` HW) | **`273.85 / 290.74`** (`30.96 ms` HW) | **Falls BELOW `300 solo` even in the impossible 6-identical-experts case** |
| **`F` `S=1, M=6` uniform `a=6` (RXE / HW)** | `97.76 / 100.05` (`59.97 ms` HW) | `88.91 / 90.80` (`66.08 ms` HW) | **`96.12 / 98.33`** (`61.02 ms` HW) | **Refutes A43's `100.05/s` HW claim for `F` solo** |
| `D` `S=8, M=8` plain agg (RXE / HW) | `122.72 / 125.54` (`60.76 ms` tgt) | `112.21 / 114.56` (`66.87 ms` tgt) | **`121.68 / 124.45`** (`61.32 ms` tgt) | Close match (`+2.62` fixed vs. `-2.06` U2) |
| `D` `S=8, M=40` uniform `a=5` agg (RXE / HW) | `176.04 / 183.38` (`227.22 ms`) | `171.44 / 178.39` (`233.32 ms`) | **`180.42 / 188.14`** (`221.70 ms`) | A43 overstates serial step by `+5.52 ms` vs. deployed `ZIP3-U2` |
| `D` `S=8, M=40` persistent `a=5` agg (RXE / HW) | `246.21 / 260.81` (`162.47 ms`) | `237.29 / 250.82` (`168.57 ms`) | **`250.31 / 265.42`** (`159.80 ms`) | Still far below `320 agg` even at 100% acceptance |

### 4.2 Are A43's `100` / `300` Solo and `320` Aggregate Conclusions Airtight?

- **`100 solo`:** Qualitatively airtight on `D` (plausible with high acceptance or suffix hits; `cand-c-v4b` already hit `91.54` on solo edit), **but A43's `F` `100.05/s` HW figure is false** on real 1214 weights (`98.33/s` ZIP3-U2, `90.80/s` logical).
- **`300 solo`:** A43's "unproved" is **too mild**. Under real 1214 `ZIP3-U2` weights, even with **0 ms drafter, 0 ms wire, 0 ms launches, and 100% acceptance** under calibrated persistent routing (`U_seq`), `M=9` is physically capped at **`205.4 tok/s`** (`43.82 ms` target-only), `M=16` at **`259.4 tok/s`** (`61.69 ms`), and `M=24` at **`296.2 tok/s`** (`81.03 ms`). Crossing `300 solo` physically requires **`M >= 25-32` near-perfect commits per step** (`M=32` target-only = `99.28 ms` -> `322.3 tok/s`), which is impossible for any `K <= 8` learned drafter on 3 x `243.6 GB/s` nodes and reachable only on long verbatim suffix bursts.
- **`320 aggregate` (`40/stream` at `S=8`):** Qualitatively airtight. Under real 1214 `ZIP3-U2` weights with 100% acceptance (`budget = 25 * a` ms):
  - At `S=8, K=4, M=40` (`a=5`, `125 ms`): `U_cap = 81.17` (RXE) / `90.42` (HW8) / `96.17` (zero wire), all far below persistent `U = 116.55` and uniform `U = 179.47`.
  - Even at `S=8, K=8, M=72` (`a=9`, `225 ms` perfect acceptance): `U_cap = 172.40` (RXE) is still below persistent `U = 172.71`, leaving zero margin for launches, kernel inefficiency, or `<100%` acceptance.

### 4.3 Major Diagnostic Clue A43 Missed in the Archived JSONs (`itl_p50_ms` / `itl_p95_ms`)

A43's `observations()` only read `itl_p99_ms`, concluding *"The data do not isolate acceptance"* on solo prose and *"Similar wall averages [at S=8] do not establish a common bottleneck or even matching M."* Inspecting `itl_p50_ms` and `itl_p95_ms` from the exact same Wave 3/4 JSONs immediately resolves both:

| Case | Arm | Rate (`tok/s`) | `itl_p50_ms` | `itl_p95_ms` | What This Proves Directly |
|---|---|---:|---:|---:|---|
| `short_solo_prose` | `D_v4b` | `39.58` | **`0.02`** | `105.36` | Multi-token bursts (`>50%` intra-burst intervals -> `a ≈ 3.8-4.2` per ~105 ms step) |
| `short_solo_prose` | `F_a30b` | `20.01` | **`88.97`** | `96.52` | **Low DFly2 acceptance (`>50%` full-step intervals -> `a ≈ 1.78`, `<1` accepted draft/step)** |
| `prose_steady_s2` | `F_a30b` | `34.18` | **`72.31-75.57`** | `119.33-120.02` | DFly2 still `<2` emitted/step when active at `S=2` (vs. `D3` `44.67`, `p50 = 0.02`) |
| `prose_steady_s8` | `F_a30b` | `68.55` | **`94.59-95.26`** | `205.10-218.75` | **Ran plain `M=8` (`SPEC_MAX_ACTIVE=3`), zero learned drafting!** |
| `prose_steady_s8` | `D3_max3` | `64.52` | **`98.11-98.68`** | `225.03-237.30` | Plain `M=8`, **`+3.5 ms/step` slower than `F_a30b`!** |
| `prose_steady_s8` | `Stock3` | `64.49` | **`98.36-99.11`** | `203.71-210.66` | Plain `M=8`, **`+3.8 ms/step` slower than `F_a30b`!** |
| `prose_steady_s8` | `D8_max8` | `68.60` | **`0.01-0.03`** | **`347.03-360.23`** | Wide `K=4` (`M <= 40`) took `~350 ms` steps, barely tying plain `M=8` (`+0.05 tok/s`) |

**Why `F_a30b` beat `D3_max3` by `~3.5 ms/step` on plain `M=8` (`68.55` vs. `64.52 tok/s`):**
In [forward.cpp:3262-3270](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:3262), when `plan.spec_verify == 0` (plain `M=8`), `cand-c-v4b` STILL loops over all 8 streams and executes `dspine2_save_predecessor` **8 separate times** (`8x` `aux_hidden_fusion` + `swa_wkv` + **16 RDMA AllReduces** + ~120 kernel launches), even though `SPEC_MAX_ACTIVE=3` disabled DSpine2 drafting! `DFly2`'s `save_predecessor` ([forward.cpp:2186-2221](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:2186)) does only local GPU `hipMemcpyAsync` + `ring_scatter` with zero GEMMs and zero RDMA calls.

### 4.4 Specific Technical Levers Checked

1. **`M=16..64` MoE `dedup_u2` vs. `grouped_u2` crossover:** [PERF_LEDGER.md:62,226-232](/workspace/HaloMesh-dfly2-fast/PERF_LEDGER.md:62) measures `dedup_moe_u2 M=16` at `2.688 ms` (`89.7%` BW) and `dedup_moe M=32` at `4.805 ms` (`~78%` BW), while `grouped_moe_u2 M=64` (BM16) takes `12.030 ms` (`~50%` BW, `<= 9.84%` lane fill). Thus `dedup_u2` beats `grouped_u2` across the entire `M=16..64` range (`MOE_GROUPED_MIN_M=65` is right), **and `M=72` (`S=8, K=8`) falls off a 50%-BW cliff into BM16 while losing A22 graphs**. A43 missed proposing widening `DecodeSchedule<64>` to `<96>` to keep `M=65..72` on `dedup_u2`.
2. **`HALOMESH_TIER1_FUSIONS=1` on Spellbreak:** Verified in all 4 `CMakeCache.txt` files (`cand-c-v4b` = `ON`, `spellbreak-a30b` = `OFF`, `spellbreak-c-v2` runtime/kernels = `OFF`). Recompiling Spellbreak with `HALOMESH_TIER1_EAGER_FUSIONS=ON` is clean and saves `~1-3 ms/step`, but cannot fix DFly2's 2x solo prose acceptance deficit.
3. **`DSpine2` vs. `DFly2` drafter cost:** `DSpine2` (`5.73 ms` at `S=1 K=8`, `11.77 ms` at `S=8 K=4` in A43; slightly faster in practice because `tail_down_proj` is `16.9 MiB` and MALL-cached) beats `DFly2` (`8.61 ms` at `S=1 K=5`, `14.97 ms` at `S=8 K=4`) in both draft latency and prose acceptance (`~4.1` vs. `~1.78` emitted/step). `DFly2` pays 5 serial DRAM reads of `~160 MB` `hidden_correction` weights (>5x the 32 MiB MALL) plus unpacked routed experts.
4. **`HALOMESH_SPEC_MULTI_K=1,2,3,4,6,8` optimal `K` per `S`:** Under our corrected real-1214 `ZIP3-U2` persistent-routing model (RXE wire):
   - At `p = 0.60`: optimal `K` is `K=3` (`S=1`), `K=2` (`S=2`), `K=2` (`S=4`), **`K=2` (`S=8`, `128.8 agg`, beating `K=4` `115.5` by `+11.5%` and `K=8` `88.0` by `+46.4%`)**.
   - At `p = 0.72`: optimal `K` is `K=4` (`S=1`), `K=3` (`S=2`), `K=3` (`S=4`), **`K=3` (`S=8`, `147.9 agg`, with `K=2` virtually tied at `147.1`, both beating `K=4` `144.3`, `K=6` `132.5`, `K=8` `120.3`)**.
   - **Corroborated by Wave 5 live silicon (`cluster-ab-wave5-20261230/master.log`):** raising `K=4 -> K=6 -> K=8` at `S=8` regressed `prose_steady_s8` from `68.60 -> 62.53 -> 62.41 tok/s` (`-9.0%`). **`K=2` and `K=3` at `S=8` have not yet been tested on silicon.**
5. **Rank-0 `rxe` vs. `irdma` at `S=8`:** At `S=8, K=4, M=40`, A39's optimistic `HW8` (`8 us, 11 GB/s`) saves `9.04-9.10 ms` (`~4.1-5.6%` of step time) over `RXE` (`14.61-14.75 ms`). On the real PCIe Gen3x4 slot (`53.10 Gb/s` duplex = `3.32 GB/s/dir`), pure link-rate speedup saves only `0.45 ms`, though hardware `irdma` also eliminates unmodeled Rank-0 CPU/LPDDR5X bus contention during collectives (a real gap in A43's serial proxy). Even Gen4x4 `irdma` (`5 us, 7.88 GB/s`) saves `8.27 ms`, far short of closing a 4.66x gap.
6. **Three high-payoff lossless levers A43 missed:**
   - **Gating and batching `dspine2_save_predecessor`:** Skip when `draft_cap == 0` (`~3.5 ms/step` immediate win on `S=8` `max3`), and batch across all `S` runs on `spec_verify` steps (`16 -> 2` RDMA ARs, `24 -> 4` phases, `8x -> 1x` weight reads).
   - **`HALOMESH_ENGRAM_ALLGATHER_EMBED=1`:** Engram is **`11.7%` of all target RDMA wire at `M=40`** (`1.312 ms -> 0.119 ms`, saving **`1.193 ms`** across just 2 layers!). A43 noted it was off by default in `B` without pricing or ranking it.
   - **Real-silicon efficiency gap (`94.9 ms` measured vs. `65.7 ms` floor at `M=8`; `~350 ms` measured vs. `~195 ms` floor at `M=40`):** Closing the `30-45%` realized-vs-roofline efficiency gap (measuring actual per-stage GPU time, `dedup_u2` BW at `M=8..40`, A22 graph hit rate, and Rank-0 `rxe` memory contention) is worth `~30-150 ms/step`, far more than any single 1-3 ms launch tweak.

---

## 5. Top 3 Concrete Next Engineering Experiments (Ranked by Expected Real Silicon tok/s Gain)

All three are `[Same-Contract 100% Lossless]`, keep native weights and exact target verification untouched, and must be gated on all four dimensions (TTFT, solo/aggregate/slowest/rolling-10s decode, cold prefill, and greedy+sampled parity).

### Rank 1: Sweep `HALOMESH_SPEC_MULTI_K=2,3` at `S=4/8` + Batch/Gate `dspine2_save_predecessor` + Add Per-Step Counter Telemetry
- **Expected real silicon gain:** **`+12% to +25%` on `S=4/8` steady prose (`68.6 -> ~78-86 agg tok/s`)** and **`+5% to +8%` on plain `S=8`** (`64.5 -> ~68.5+ agg tok/s`), with significantly lower ITL p99 and better rolling-10s floor.
- **Why #1:** Lowest engineering risk, highest immediate silicon payoff. Wave 5 already confirmed `K=6/8` regress `S=8` prose by `-9%`, while our corrected `ZIP3-U2` model peaks sharply at `K=2..3` (`M=24..32`, avoiding `M=40` expert explosion while staying inside fast `dedup_u2` and A22 graph bounds). Simultaneously skipping `dspine2_save_predecessor` when `draft_cap == 0` and batching it across all `S` runs (`forward.cpp:3192,3262`) removes the proven `~3.5 ms/step` dead tax. Instrumenting `(M, U, K, accepted, A22_hits, step_ms)` in a non-timed debug/counter pass directly identifies the remaining bottleneck.

### Rank 2: Profile & Close the Real-Silicon Efficiency Gap at `M=8..40` + Enable `HALOMESH_ENGRAM_ALLGATHER_EMBED=1` + Widen `dedup_u2` (`DecodeSchedule<96>`)
- **Expected real silicon gain:** **`+8% to +15%` across `S=1..8`** (`M=8` `95 ms -> ~80-85 ms`, `M=24..40` `-20 to -50 ms/step`), plus eliminating the 50%-BW BM16 cliff whenever `M` crosses `65..72` (e.g., hybrid suffixes or `K=8` edits).
- **Why #2:** Measured plain `M=8` (`94.9 ms`) runs at `69%` of the `65.7 ms` `ZIP3-U2` floor and `D8_max8` `S=8` (`p95 ~350 ms`) runs at `~55%` of the `~195 ms` persistent floor. A per-stage `hipEvent` + RDMA timestamp breakdown on `M=8` and `M=24..40` will expose whether the missing `30-150 ms` sits in `dedup_u2` DRAM utilization, `A22` single-cell graph-key conflicts during staggered arrivals, or Rank-0 `rxe` memory contention. Turning on `ENGRAM_ALLGATHER_EMBED=1` cuts `1.19 ms` of `M=40` wire immediately, and widening `DecodeSchedule<64>` to `<96>` keeps `M=65..72` off BM16.

### Rank 3: Fixed-`M=1` Parity Certification + Solo/Low-`S` Effective Acceptance Upgrade (`DSpine2` Confidence Calibration & Hybrid Suffix Room `>16`)
- **Expected real silicon gain:** **`+15% to +30%` on `S=1/2` (`39.6 -> ~46-52 tok/s` solo prose, `91.5 -> ~105+ tok/s` solo edit)** while closing the parity gate cleanly.
- **Why #3:** First run a fast `SPEC_ENABLED=0` (`M=1`) fixed-shape parity test across `cand-c-v4b`, `spellbreak-a30b`, and `stock-b8` to certify zero fusion/rollback bugs independent of `M`-boundary rounding. Then expand `kDspine2HybridMaxRows` (`16` currently leaves zero room at `S >= 8` and tight room at `S=2/4`) and retune `DSPINE2_MIN_CUM_PROB` using real measured `U(S, M)` and acceptance curves (fixing the `14.505 GB` vs. `ZIP3-U2` ratio in `dspine2.cpp:446`). For Track 2 (`DFly2`), only invest further after a checkpoint-matched drafter raises prose acceptance above `a > 2.5` and `hidden_correction` stops thrashing the 32 MiB MALL 5x per step.

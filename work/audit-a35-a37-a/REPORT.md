# Independent Audit Report: A35 & A37 (Task LN-AUD-A35-A37)

**Overall Verdict: BLOCK** before starting a Track 4 `G + P` host runtime prototype based on A35's claimed `8x` or `16x` 409,600-token residency margins.

- **A35 (`a35-obl-gguf-proposer-residency`): BLOCK.** Native weights are untouched and every number in `REPORT.md` reproduces cleanly from `obl_proposer_solver.py` (0/262 table mismatches, 13/13 unit tests passing). The fit claims do not survive real Strix Halo constraints: every `G + P` layout exceeds a 110 GiB GTT cap by 5.85 to 10.46 GiB on Rank 0, and even on 128 GiB RAM / 122 GiB GTT the Rank-0 `+583 MB` and `+1.19 GB` margins are erased by dropped Rank-0 Tool Armor + Control-Plane RSS (`~1.67 GB` above A35's flat 4 GiB OS line) and an undersized 4 GiB workspace placeholder. The timing solver also ignores `layout` completely, omitting `51.12 MB/round` of Rank-0 RDMA KV/index gathers for `peers` (`+7.9` to `+26.0 ms` at `S=8, k=3`) and `144.7` to `442.4 MB/round` for `16x all` (`+22.4` to `+223.1 ms`).
- **A37 (`a37-lean4-flash2049-a35-proofs`): APPROVE WITH CAVEATS.** All 26 theorems compile cleanly in Lean 4.36.0 with zero `sorry`, zero custom axioms, zero `native_decide`, and no echo-spec or vacuity traps. The Flash 2049-block shortlist, round-robin page bijection, and 1-step exact rejection-sampling theorems prove real mathematical contracts. Four formal-to-runtime boundary gaps remain (IEEE-754 total-order / NaN / signed-zero handling, hardcoded `3265` single-session pages, missing multi-step speculative-chain induction, and the `float32`/`double` softmax normalization boundary proven in Spellbreak `a30b`).

---

## 1. Independent Verification Summary

All CPU checks ran pinned to CPU 1 (`taskset -c 1`), read-only on `/workspace/HaloMesh-DSpine-study-20261228/lab/`, with `/tmp` scratch removed afterward.

| Target | Command / Check (CPU 1) | Result |
|---|---|---|
| A35 unit tests | `PYTHONDONTWRITEBYTECODE=1 taskset -c 1 python3 -B -m unittest discover -s .../a35-obl-gguf-proposer-residency -v` | **PASS** (13/13 tests in 0.132 s) |
| A35 CLI + report parity | Ran `obl_proposer_solver.py memory`, `rates` (2,241 lines = header + 2,240 rows), `rates --extra 10`, and cross-checked all 262 table entries in `REPORT.md` | **PASS** (0 mismatches; `D3,8,12,edit,0.85` at `--extra 10` = `564,246 us`, `12.973` mean, `5.4` floor) |
| A37 digests | `sha256sum HaloMeshFlash2049AndA35.lean verify_lean.sh` | **PASS** (`3cbd6be6...` and `f3fa47b5...` match `REPORT.md` exactly) |
| A37 Lean 4.36.0 direct compile | Direct `lean -j1` on a `/tmp` copy against local Mathlib v4.36.0 cache (`commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`) | **PASS** (exit 0, zero warnings; 25 theorems use only `[propext, Classical.choice, Quot.sound]`, `Sampling.raw_ticket_counts` uses 0 axioms) |
| A37 `verify_lean.sh` copy | Ran `/tmp` copy with `taskset -c 1` | **PASS** (`26/26 exact axiom reports`) |
| A37 adversarial Lean checks | Compiled independent `AdversarialAudit.lean` importing `HaloMeshFlash2049AndA35` | **PASS** (verified `n=409647` + boundary lengths, descending-block-tiebreak counterexample, `k+1` tightness, rank preservation, broken-normalization counterexample, and explicit `Pages` inverses) |
| Spellbreak FP32/FP64 drift repro | Python `numpy` test at `V=262,144`, `T=0.6f` | **VERIFIED** (`q_buggy = 1.000000476837 > 1.0`, `q_fixed = 1.0`, and `1e-6` `sum_v` drift yields `reject_prob = 1e-6` with `residual_mass = 0.0`) |

---

## 2. Audit of A35: Track 4 OBLITERATUS GGUF Residency & Timing Solver

Files audited:
- [REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a35-obl-gguf-proposer-residency/REPORT.md)
- [obl_proposer_solver.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a35-obl-gguf-proposer-residency/obl_proposer_solver.py)
- [test_obl_proposer_solver.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a35-obl-gguf-proposer-residency/test_obl_proposer_solver.py)

Cross-checked primary sources:
- [a02 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a02-400k-per-rank-residency/REPORT.md), [residency_model.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a02-400k-per-rank-residency/residency_model.py), [observed-b.json](/workspace/HaloMesh-DSpine-study-20261228/hardware-29/observed-b.json)
- [a12 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a12-mistral-stock-vs-obl-gguf/REPORT.md), [a25 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a25-mistral-hybrid-manifest/REPORT.md), [flash_manifest_planner.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a25-mistral-hybrid-manifest/flash_manifest_planner.py)
- [a10 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a10-slowest-rank-rdma-overlap/REPORT.md), [a14 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a14-dsa-overlap-gdp-rollback-budget/REPORT.md), [a31 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a31-distributed-index-scoring/REPORT.md), [a39 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a39-rdma-wire-overlap-audit/REPORT.md)
- [parent-params.json](/workspace/HaloMesh-DSpine-study-20261228/research128/obl/public/parent-params.json), [llama-src-models-nemochonk.cpp.txt](/workspace/HaloMesh-DSpine-study-20261228/research128/obl/public/llama-src-models-nemochonk.cpp.txt)

### 2.1 Native Weight Integrity: PASS

- `G` weights `(86,579,575,116 / 83,146,066,252 / 83,145,345,356 B)` match A25's raw GGUF `--no-mtp` ledger byte-for-byte (`251,991,779,660` unique + `2 x 439,603,532` replicated F32, including the `3,430,520,832 B` mmproj on Rank 0). Zero weight splicing and zero re-quantization.
- `P` private proposer weights `(4,146,412,384 / 4,146,288,466 / 4,134,545,230 B)` match A25's `parent_proposer` (`12,427,241,984` unique + `4,096` replicated F32 bias, private `lm_head` and private embedding in arms B, D1, D3).
- Arm C's embedding alias is clearly quarantined as a policy relaxation outside strict no-sharing mode. BF12+CSR / HMZ3 rows in `weights()` only model reversible packing on `P`'s vocab matrices and explicitly rule out a packing-only fix.

### 2.2 Blocking Finding #1: Strix Halo 110 GiB GTT Cap Violated Across Every `G + P` Fit

In `obl_proposer_solver.py:21-25`, A35 budgets strictly against flat 128 GiB physical RAM (`((128 - 3 - 10) << 30) - 2,684,657,664 - 369,098,752 * [r==0]`). It never checks the GPU GTT allocation ceiling.

Per A02 `residency_model.py:192-194`, A35's overhead splits into:
- Host-only OS reserve: `4 GiB` per rank
- GPU/GTT-resident overhead: `4 GiB` scratch + `1 GiB` graphs + `1 GiB` fragmentation + `2,684,657,664 B` (`2.500 GiB`) pinned RDMA rings + `369,098,752 B` (`0.344 GiB`) Rank-0 vision cache = **`8.844 GiB` on Rank 0** (`8.500 GiB` on Ranks 1/2).

Even if we generously move every host-only session field (`maps + ids + FP64 q`, totaling `63.91 MB` at `8x` D3 M12 and `127.83 MB` at `16x` D3 M12) out of GTT into host CPU RAM, the remaining GPU-only footprint fails a **110 GiB (`118,111,600,640 B`) GTT cap** on every `G + P` configuration:

| Configuration (409,600 prompt + 8,192 output) | Rank | GPU W+Sess (GiB) | + A35 GPU Ovh (GiB) | vs 110 GiB GTT | vs 122 GiB GTT (`observed-b.json`) | A35 Reported Margin (128 GiB) |
|---|---:|---:|---:|---:|---:|---:|
| `G` only M1 (A25 ctrl, 8x) | 0 | 105.778 | 114.622 | **-4.622 GiB** | +7.378 GiB | +6,848.01 MB |
| A25 `P` peers-only isolation (8x) | 0 | 111.613 | 120.457 | **-10.457 GiB** | +1.543 GiB | +583.23 MB |
| A25 `P` peers-only isolation (8x) | 1 / 2 | 110.215 / 110.203 | 118.716 / 118.703 | **-8.716 / -8.703 GiB** | +3.284 / +3.297 GiB | +2,452.90 / +2,466.55 MB |
| `D3 M12 peers` (8x) | 0 | 110.985 | 119.829 | **-9.829 GiB** | +2.171 GiB | +1,193.09 MB |
| `D3 M12 peers` (8x) | 1 / 2 | 109.588 / 109.575 | 118.088 / 118.075 | **-8.088 / -8.075 GiB** | +3.912 / +3.925 GiB | +3,062.77 / +3,076.42 MB |
| `B M4 peers` (8x) | 0 | 110.421 | 119.265 | **-9.265 GiB** | +2.735 GiB | +1,799.11 MB |
| `D3 M12 all` (16x) | 0 | 107.005 | 115.849 | **-5.849 GiB** | +6.151 GiB | +5,402.50 MB |
| `D3 M12 all` (16x) | 1 / 2 | 103.790 / 103.779 | 112.291 / 112.279 | **-2.291 / -2.279 GiB** | +9.709 / +9.721 GiB | +9,223.81 / +9,236.28 MB |
| `A M12 rep` (8x, no `P`) | 0 | 107.122 | 115.966 | **-5.966 GiB** | +6.034 GiB | +5,392.11 MB |
| `A M12 all` (16x, no `P`) | 0 | 100.739 | 109.583 | **+0.417 GiB** | +12.417 GiB | +12,232.30 MB |

Key takeaway:
- Under a **110 GiB GTT cap**, Rank 0's `weights + GPU sessions` alone (`110.985` to `111.613 GiB`) already exceed 110 GiB for every `8x peers` arm before allocating a single byte of workspace, HIP graphs, RDMA rings, or vision cache. `16x D3 M12 all` exceeds 110 GiB GTT by `5.849 GiB` on Rank 0 and `2.29 GiB` on peers.
- Raising GTT to `122 GiB` (`130,996,502,528 B`, as observed in `hardware-29/observed-b.json`) is mandatory for ANY `8x` Flash layout, and even then only leaves `6.00 GiB` of non-GTT host RAM out of 128 GiB on Rank 0.

### 2.3 Blocking Finding #2: Dropped Rank-0 Armor/Control-Plane RSS and Undersized Workspace/Transient Buffers Wipe Out Rank-0 Margins

Even on `128 GiB RAM / 122 GiB GTT`, A35's Rank-0 margins (`+583 MB` isolation, `+1,193 MB` `D3 M12 peers`, `+1,799 MB` `B M4 peers`, `+5,402 MB` `16x D3 M12 all`) omit concrete memory consumers present in real HaloMesh operation:

1. **Tool Armor (`libhalomesh_armor.so` + CPU decision model) + Rust Control-Plane RSS on Rank 0 (`0 B` extra budgeted):**
   - `obl_proposer_solver.py:24-25` charges a flat `4.000 GiB` OS reserve on all three ranks identically. Rank 0 receives zero extra host allowance over Ranks 1 and 2.
   - Real cluster telemetry in [observed-b.json](/workspace/HaloMesh-DSpine-study-20261228/hardware-29/observed-b.json) (analyzed in [a02 REPORT.md:111-115](/workspace/HaloMesh-DSpine-study-20261228/lab/a02-400k-per-rank-residency/REPORT.md#L111-L115)) shows Rank 0's host residual is **`5,962.0 MB` (`5.553 GiB`)** versus **`4,260.6 MB` (`3.968 GiB`)** and **`4,139.9 MB` (`3.856 GiB`)** on Ranks 1 and 2.
   - That real Rank-0 excess (`+1,701` to `+1,822 MB` over peers; **`+1,667.1 MB` above A35's `4 GiB` OS line**) immediately flips:
     - A25 `P` peers-only isolation (`8x`): `+583.2 MB` -> **`-1,083.8 MB` (OOM)**
     - `D3 M12 peers` (`8x`): `+1,193.1 MB` -> **`-474.0 MB` (OOM)**
     - `D1 M12 peers` (`8x`): `+1,226.6 MB` -> **`-440.4 MB` (OOM)**
     - `B M4 peers` (`8x`): `+1,799.1 MB` -> `+132.0 MB` (then OOM on workspace/vision below).
2. **Workspace placeholder (`4.000 GiB`) is already smaller than HaloMesh's real DeepSeek workspace before Flash's larger geometry and second model `P`:**
   - HaloMesh's real DeepSeek dual-lane workspace + staging ([a02 REPORT.md:94-109](/workspace/HaloMesh-DSpine-study-20261228/lab/a02-400k-per-rank-residency/REPORT.md#L94-L109)) is **`5,224.5 MB` (`4.866 GiB`)**, already **`929.5 MB` over** A35's `4.000 GiB` placeholder.
   - Mistral 5 Flash ([parent-params.json](/workspace/HaloMesh-DSpine-study-20261228/research128/obl/public/parent-params.json) and [llama-src-models-nemochonk.cpp.txt:255-287](/workspace/HaloMesh-DSpine-study-20261228/research128/obl/public/llama-src-models-nemochonk.cpp.txt#L255-L287)) is wider on every major axis: `dim=5,632`, `3x` hyper-connection wide residual (`16,896`), `512` experts with `top-10` routing (`1.67x` routed activations/token vs DeepSeek top-6), `vocab=262,144` (`2.03x`), `dsa topk=2,048` (`4x`), plus private proposer `P`'s activations.
3. **Pixtral `1540x1540` vision encoder scratch and upload buffers on Rank 0 (`0 B` budgeted):**
   - A35 only charges `32 x 1,024 x 5,632 x 2 = 369.1 MB` for the 32-slot vision cache. DeepSeek's smaller vision encoder requires an extra **`250.4 MB`** of scratch and upload buffers beyond its cache (`a02/residency_model.py:114-115`). Pixtral's 12,100-patch (`1540x1540`, `intermediate_size=6,144`) encoder will be at least comparable.
4. **Specific unbudgeted Flash transient & remote-gather buffers:**
   - **Target FP32 logits (`unemb_logits_in_fp32: true`):** `100.66 MB` at `S=8, M=12` (96 rows); `201.33 MB` at `S=16, M=12` (192 rows).
   - **Exact FP64 `p` + residual sampling scratch:** A35 budgets `k * 262,144 * 8 B` for `q` per session, but `0 B` for `p` and residual/CDF buffers during verification: `33.55 MB` (`S=8`) / `67.11 MB` (`S=16`).
   - **Decode index FP32 score buffer (`rows x 409,600 x 4 B`, 1x / 2x double-buffered radix):** `157.29–314.57 MB` (`S=8, M=12`); `314.57–629.15 MB` (`S=16, M=12`).
   - **Dual-lane 4,096-row prefill `P` catch-up hidden buffer:** A35 only budgets `m * 5,632 * 4 = 270 KB` per session (`obl_proposer_solver.py:85`), omitting the `2 x 4,096 x 5,632 x 4 = 184.55 MB` streaming hidden-row buffer needed to populate `P`'s KV/index cache during prefill chunks.
   - **Dual-lane Flash index gather staging:** Per [a31 REPORT.md:72](/workspace/HaloMesh-DSpine-study-20261228/lab/a31-distributed-index-scoring/REPORT.md#L72), Flash 4,096-row index gather needs `33.57 MB/lane` (`67.14 MB` dual-lane), exceeding HaloMesh's `10.49 MB` `kGatherBytes`.
   - **Remote gathered KV staging (for A35's recommended order-preserving gather):** `16.78 MB` on Rank 0 for `P` at `S=8` (`33.55 MB` at `S=16`), plus for `16x all` striped target `G` (`U=5,429` at `M=12`): `30.58 MB` (1 layer staged at a time) up to `366.91 MB` (if staged across 12 layers).
   - **Unaligned payloads:** A35 sums raw unaligned tensor sizes without 256-byte GPU buffer alignment padding, GGUF headers/alignment (`19.29 MB`), host page-pool refcounts/free lists, or 262K-vocab Tekken tokenizer structures.

Summing just the measured Rank-0 Armor/Control-Plane excess (`1.67 GB`), the DeepSeek-equivalent workspace shortfall (`0.93 GB`), the DeepSeek-equivalent vision scratch (`0.25 GB`), and the transient Flash buffers above (`0.56–0.72 GB` at `8x`, `0.87–1.52 GB` at `16x`) adds **`3.41–3.57 GB`** at `8x` and **`3.72–4.37 GB`** at `16x`. Even on `122 GiB GTT / 128 GiB RAM`:
- Every `8x` `G + P peers` arm (`B M4`, `D1 M12`, `D3 M12`) goes **negative (`-1.61 GB` to `-2.38 GB`)**.
- `16x D3 M12 all` shrinks from `+5.40 GB` to `+1.03–1.68 GB` before Flash-specific MoE workspace expansion or fragmentation, while still failing 110 GiB GTT by `> 5.85 GiB`.

### 2.4 Blocking Finding #3: Unaccounted RDMA & Rank-Skew Costs of `peers` and `all` Layouts

In `obl_proposer_solver.py:114-130`, `round_us(arm, n, m, extra=0)` does not take `layout` at all, does not support `S=16`, and prices every `peers` configuration as if `P`'s KV and index caches were locally resident and 3-way balanced across all 3 ranks.

#### A. Rank-0 Remote Attention Cost Under `peers` (`0 / 1,633 / 1,632`)

Because `P` is TP=3 sharded across all 3 ranks (`4.15 GB` of `P` weights on Rank 0, including 1/3 of `wq` and `wo`), Rank 0 owns ~11 of `P`'s 32 attention heads while holding **0 pages** of `P`'s BF16 KV cache (`1,024 B/pos`) and **0 pages** of `P`'s FP8 index (`132 B/pos`).

- **Option A (Order-preserving KV gather to Rank 0, recommended in `A35/REPORT.md:67`):**
  For each sequential draft step `j = 1..k`, Ranks 1 and 2 must send Rank 0:
  1. Both local top-2048 index shortlists: `2 * S * 2,048 * 8 = 32,768 * S` B
  2. All 2,048 selected BF16 KV rows: `S * 2,048 * 1,024 = 2,097,152 * S` B (`2.097 MB/stream`)
  Total Rank-0 ingress = **`2.130 MB * S` per step** -> **`51.12 MB`** across `k=3` steps at `S=8` (`17.04 MB` for `D1` `k=1`).
  (Note: A35's `round_us` also charges `M` full headless passes of `P` including `scan` for catch-up. Primary source [llama-src-models-nemochonk.cpp.txt:290-324](/workspace/HaloMesh-DSpine-study-20261228/research128/obl/public/llama-src-models-nemochonk.cpp.txt#L290-L324) shows `wk`, `wv`, and `indexer_attn_k` only depend on `attn_norm(eh_proj(concat(enorm(e), hnorm(h))))`, so committed-row catch-up can skip `P` attention/MoE and only push `1,156 B/row` KV+index writes to Ranks 1 and 2. If catch-up did run full `P` attention as `round_us` models, `k + M = 15` steps would hit **`255.59 MB`** into Rank 0.)

| Link Profile (from A10 / A31 / A39 / Strix Halo) | `D1 M12` `S=8` (`k=1`, 17.04 MB) | `B M4` / `D3 M12` `S=8` (`k=3`, 51.12 MB) | `D3 M12` `S=8` if `k+M=15` (255.59 MB) |
|---|---:|---:|---:|
| Hist proxy, 2 indep edges (6.40 GB/s, 8.07 us) | +2.68 ms | **+8.03 ms** | +40.16 ms |
| Hist proxy, R0 shared RX (3.20 GB/s, 8.07 us) | +5.34 ms | **+16.02 ms** | +80.08 ms |
| Strix Halo E810 PCIe 4.0 x4 (~6.5 GB/s shared slot, 5 us) | +2.63 ms | **+7.89 ms** | +39.47 ms |
| Soft-RoCE MS indep (4.0 GB/s, 80 us) | +4.42 ms | **+13.26 ms** | +66.30 ms |
| Soft-RoCE MS R0 shared (2.0 GB/s, 80 us) | +8.68 ms | **+26.04 ms** | +130.20 ms |
| Optimistic HF indep (22.0 GB/s, 8 us) | +0.79 ms | **+2.37 ms** | +11.86 ms |

- **Option B (Alternative A35 missed: CP2 partial-state merge on Ranks 1 & 2 for `P` only):**
  Because `P` is only a proposer and `G`'s rejection sampler is exact for any well-defined proposal distribution `q`, changing `P`'s internal attention reduction order does **not** break losslessness of `G`! If Rank 0 sends its 11 Q heads (`5,632 * S` B) to Ranks 1 and 2, and Ranks 1 and 2 return partial FP32 `(max, sum, 256-dim O)` states (`2 * 11 * 258 * 4 * S = 22,704 * S` B) plus index shortlists (`32,768 * S` B), Rank-0 wire drops **35x** from `51.12 MB` to **`1.47 MB`** (`k=3, S=8`, `< 0.6 ms` on hist proxy), trading RDMA volume for `1.5x–3x` `P` attention compute skew on Ranks 1 and 2.

- **1.5x Peer Index-Scan Imbalance (`obl_proposer_solver.py:128-129`):**
  `round_us` divides `scan = 409,600 * 132` by 3-rank aggregate `636 GB/s` (`0.085 ms/stream/pass`). Under `peers`, Rank 0 holds 0 index pages and Ranks 1 and 2 each scan half at `212 GB/s` (`424 GB/s` aggregate, `0.1275 ms/stream/pass`), **1.5x slower**: `+1.02 ms` for `k=3, S=8` (`+5.10 ms` under A35's `k+M=15` formula).

#### B. `16x all` Striped Target `G` Remote KV Gather (Partial-State Merge Forbidden by Parity)

For target `G`, [a14 REPORT.md:107](/workspace/HaloMesh-DSpine-study-20261228/lab/a14-dsa-overlap-gdp-rollback-budget/REPORT.md#L107) showed CP3 partial-state merge changes 97,103 / 131,072 FP8 outputs, so A35 requires order-preserving KV gathering before attention. Across 12 DSA layers (`528 B/KV row`), each rank receives 2/3 of `U` unique selected rows plus index shortlists:

| `S=16 all` Target `G` Case | Remote KV + Index RX / Rank / Round | Hist Proxy (6.40 / 3.20 GB/s) | E810 (~6.5 GB/s) | Soft-RoCE MS (4.0 / 2.0 GB/s) | Optimistic HF (22 GB/s) |
|---|---:|---:|---:|---:|---:|
| `M=1` (`U=2,048`) | 138.41 + 6.29 = **144.70 MB** | 22.79 / 45.40 ms | 22.38 ms | 38.10 / 74.27 ms | 6.77 ms |
| `M=4` (`U=2,970`) | 200.72 + 25.17 = **225.89 MB** | 35.48 / 70.76 ms | 34.87 ms | 58.39 / 114.87 ms | 10.46 ms |
| `M=12` (`U=5,429`) | 366.91 + 75.50 = **442.41 MB** | **69.29 / 138.39 ms** | **68.18 ms** | **112.52 / 223.13 ms** | **20.30 ms** |

#### C. Additional `round_us` Accounting Defects (`Should Fix`)

1. **Omitted replicated F32 read traffic (`obl_proposer_solver.py:120`):** `fixed = 248561258828 - 215620780032 - 2952790016` counts `G`'s `439,603,532 B` of F32 tensors once instead of 3x (replicated on all 3 ranks), undercharging `879,207,064 B` (`+1.382 ms/round` at `636 GB/s`).
2. **Omitted `P` TP3 collectives:** Each sequential draft step needs embedding/bridge, attention `wo`, MoE FFN, and sharded `lm_head` collectives (`>= 4` collectives/step = `12` for `k=3`), none priced in the flat 3 ms reserve.
3. **Unbatched `n *` `P` weight reads vs overcharged catch-up (`obl_proposer_solver.py:128-129`):** Multiplying `3,601,978,880 B` by `n` assumes `S=8` streams read `P`'s weights 8 separate times instead of batching, and charging `m` full headless MoE+scan catch-up passes overstates catch-up relative to `nemochonk.cpp`'s KV-write-only path. These pessimistic terms partially mask the omitted RDMA costs in `round_us`, making the timing table unreliable in both directions.

---

## 3. Audit of A37: Lean 4.36.0 Proofs (`HaloMeshFlash2049AndA35.lean`)

Files audited:
- [HaloMeshFlash2049AndA35.lean](/workspace/HaloMesh-DSpine-study-20261228/lab/a37-lean4-flash2049-a35-proofs/HaloMeshFlash2049AndA35.lean)
- [verify_lean.sh](/workspace/HaloMesh-DSpine-study-20261228/lab/a37-lean4-flash2049-a35-proofs/verify_lean.sh)
- [REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a37-lean4-flash2049-a35-proofs/REPORT.md)

### 3.1 Axiom & Integrity Check: PASS

- Direct Lean 4.36.0 compilation (`lean -j1`) succeeded with exit code 0 and zero diagnostics.
- Full manual inspection of all 402 lines confirmed zero `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `partial`, `opaque`, `@[extern]`, `@[implemented_by]`, or `set_option` escapes.
- Every `#print axioms` output matched `REPORT.md` line-for-line: 25 theorems depend only on `[propext, Classical.choice, Quot.sound]`, and `Sampling.raw_ticket_counts` depends on zero axioms. `raw_residual_fails` uses `decide +kernel` (kernel reduction, no compiler trust).
- Minor script portability nit: `verify_lean.sh:3` hardcodes `taskset -c 13`, which fails on hosts with fewer than 14 logical CPUs. Parameterize as `${CPU_PIN:-1}`.

### 3.2 Critical Spec Audit: `namespace Flash` (A33 2049-Block Shortlist)

**Verdict: SOUND AND NON-VACUOUS (with IEEE-754 runtime boundary caveats).**

- **Real mathematical contract, zero echo/vacuity:**
  - `ahead` and `topK` define a strict total order (higher score wins, smaller ID breaks ties). `winner_count` proves `(topK k ids score).card = min k ids.card`, proving non-vacuity.
  - `peak_witness` proves the core combinatorial insight: every block strictly ahead of a winner `i`'s block supplies a distinct token `w ∈ ahead ids score i`. Crucially, at the score-tie boundary (`peak c = peak (block i) = score i` with `c < block i`), monotonicity of integer division (`w / 8 < i / 8 -> w < i`) forces `w < i`, so `w` still beats `i`.
  - `pin_preserves` proves inserting `pin = block (n - 1)` never displaces any of the original `topK k` blocks.
  - `exact_ordered` holds universally for **all `k n : ℕ`, all `score : ℕ -> α`, and both `mask : Bool`**. We independently proved in Lean (`AdversarialAudit.lean`):
    1. `Exact 2048 409647 2049 score mask` (non-divisible real benchmark context `409,647`, partial trailing block `51205`) plus `n = 0, 1, 7, 9` and `k = 0` all instantiate directly.
    2. **Sharpness (anti-echo check):** Changing Stage-1 block tie-breaking to descending block ID (`descending_block_tiebreak_fails`) immediately drops true dense winner token `0` at `k=1, n=24` with constant scores.
    3. **Bound tightness:** `shortlist_needs_k_plus_1` witnesses `(shortlist 1 24 score false).card = 2 = k + 1` when the newest block is not in the top `k`.
    4. **Rank preservation:** `rank_preserved_in_retained` proves every winner has the exact same predecessor finset (hence identical 0-based rank) in `retained` as in `tokens`.
  - Note on `∀ order, restore order sparse = restore order dense`: this is a 1-line `congrArg` corollary of `sparse = dense`, which is honest and directly models ascending-ID output replay (`order = List.range n`).

- **Runtime boundary caveats to enforce in Track 4 GPU kernels:**
  1. **IEEE-754 `float32` is NOT `[LinearOrder α]`:** The GPU scorer must reject `NaN` fail-closed (`HM_NONFINITE`) and canonicalize `-0.0f` to `+0.0f` before bit-order comparisons or radix sorting (matching A31).
  2. **Matching tie-break direction in BOTH stages:** Stage 1 (block peak selection) MUST break ties by **smaller block ID** (`c < b`), matching Stage 2 (**smaller token ID**, `j < i`). As proven by `descending_block_tiebreak_fails`, an unstable or descending Stage-1 sort breaks exactness silently on tied peaks.
  3. **Fixed block size 8:** `block i := i / 8` matches HaloMesh's 8-key block maxima; any other block width `B` requires confirming `B > 0` monotonicity (trivial generalization).

### 3.3 Critical Spec Audit: `namespace Pages` (A35 Round-Robin Page Map)

**Verdict: SOUND, NARROW SCOPE.**

- `peer_bijection`, `stripe_bijection`, `owner_count`, and `page_counts` accurately prove bijectivity of `g -> (1 + g % 2, g / 2)` onto `0/1633/1632` and `g -> (g % 3, g / 3)` onto `1089/1088/1088` on `g < 3265` (we also verified explicitly in Lean that `2*s + (r-1)` and `3*s + r` are true right-inverses matching `REPORT.md`).
- **Scope gaps for Track 4 runtime:**
  1. Hardcodes `3265` pages (409,600 prompt + 8,192 output + `m <= 128`). Does not cover `524,288` (`4,161` pages), `1,048,576` (`8,192` pages), or A01's 16,384-output (`3,330` pages). Should be parameterized over arbitrary `P : ℕ`.
  2. Models a static single-session slab, not a multi-session refcounted prefix pool with dynamic free-list allocation and rollback page reclamation.

### 3.4 Critical Spec Audit: `namespace Sampling` (A35 Rejection Sampling & FP Boundary)

**Verdict: SOUND 1-STEP EXACT-FIELD PROOF; CRITICAL FLOATING-POINT & MULTI-STEP BOUNDARY GAPS.**

- `acceptance`, `residual_eq`, `rejection_mass`, `correction_law`, `correction_mass`, `split_output`, `exact_marginal`, `rational_marginal`, `real_marginal`, `raw_residual_fails`, and `raw_ticket_counts` cleanly prove exact 1-step marginal preservation `P(output = x) = p(x)` over any strictly ordered field `K`, with no common-support restriction and a clean negative witness showing why normalizing by `Z = mass p q` is required.
- **Four runtime boundary caveats (must be closed in Track 4 C++/HIP code):**
  1. **Floating-point `double` vs `float32` mismatch (Spellbreak `sharded_softmax_prob` hazard):**
     A37 assumes exact field arithmetic with exact normalization `∑ p = 1` and `∑ q = 1`. On HaloMesh's real `V = 262,144` TP=3 sharded logits path, GPU kernels (`k_logits_softmax_stats` / `k_logits_verify_stats`) must stay **0 FP64** (per HaloMesh's mandatory ISA audit in `ops/AGENTS.md`) and compute `float scaled = logit * inv_t`. As proven in [spellbreak-a30b REPORT.md:27-51](/workspace/HaloMesh-DSpine-study-20261228/lab/spellbreak-a30b/REPORT.md#L27-L51) and reproduced in our `V = 262,144, T = 0.6f` test:
     - Promoting to `double` before scaling yields `q_buggy = 1.000000476837 > 1.0`, tripping fail-closed `HM_ENGINE_E_PROTOCOL` across all 3 ranks.
     - Even after fixing scaling (`sharded_softmax_prob`), mixing `expf` GPU sums with `double` host exponentials produces `∑ p = 1 + δ_p`, `∑ q = 1 + δ_q`. As proven in our Lean theorem `broken_normalization_breaks_rejection_mass` and Python Test 3, `reject p q - mass p q = δ_q - δ_p`: at high acceptance (`p ≈ q`), a `-1e-6` `sum_v` drift on `q` creates **`reject_prob = 1e-6` while `residual_mass = 0.0`**, causing divide-by-zero or silently returning token `0` if passed to `math.cpp:696` (`sample_distribution`)!
  2. **Fail-closed `q(x) = 0` vs totalized `accept a 0 = 0`:** In Lean, `accept a 0 = 0` is algebraically harmless because `outputWith` multiplies by `q y = 0`. In runtime code, observing a proposed token `x` with `q(x) <= 0` or non-finite `p`/`q` MUST fail closed (`HM_ENGINE_E_PROTOCOL`), never silently reject.
  3. **Single-step only (no multi-step chain / bonus / rollback induction):** `exact_marginal` covers one token position. Track 4 needs multi-step induction covering `k` neural steps + `M - 1 - k` suffix point-mass steps, stopping and discarding the tail on the first rejection, emitting a fresh bonus token only on full acceptance, prefix-only choice of proposer source/width, and EOS/budget cutoffs.
  4. **Exact acceptance coin & `FP64` host budget:** Use `u * q(x) < p(x)` (avoiding `p / q` division rounding) with independent RNG streams, normalize materialized host `p` and `q` in `double` by their own exact `double` sums (or use `sharded_softmax_prob` with an explicit fail-closed check on `residual_mass <= 0.0`), and keep GPU kernels strictly FP32/BF16 (`0 FP64`).

---

## 4. Required Fixes Before Starting the Track 4 Host Runtime Prototype

1. **Fix A35's memory model to enforce Strix Halo GTT + real Rank-0 RSS (`Blocking`):**
   - Split budgets explicitly into **GPU/GTT** (checked against actual configured GTT: 110 GiB vs 122 GiB) and **Host CPU RAM** (checked against 128 GiB minus 3 GiB safety floor).
   - Add Rank-0's real Tool Armor + Control-Plane RSS delta (`+1.67 GB` minimum from `observed-b.json`, or measured target figure), actual Flash workspace (replacing the undersized 4 GiB placeholder), Pixtral vision scratch (`>= 250 MB`), FP32 logits, FP64 `p`/residual buffers, decode index scores, dual-lane prefill `P` catch-up hidden buffer (`184.6 MB`), Flash index gather staging (`67.1 MB`), and remote KV gather staging.
   - Re-solve the true maximum safe session count `S` under both 110 GiB and 122 GiB GTT before writing runtime admission code. (At 110 GiB GTT, `8x` `G + P` does not fit at 409,600 tokens; even at 122 GiB GTT, `8x` `G + P peers` needs either reduced session concurrency, e.g. `S <= 6–7`, or striped `all` placement for `G` too.)
2. **Fix A35's `round_us` to model `layout` (`rep` / `peers` / `all`), RDMA, and rank skew (`Blocking`):**
   - Pass `layout` into `round_us`, add `S=16`, charge `peers` `1.5x` index-scan skew and Rank-0 RDMA transfer cost, and explicitly compare **Option A (KV gather, `51.12 MB` at `S=8, k=3`)** vs **Option B (CP2 partial-state merge on Ranks 1 & 2 for `P` only, `1.47 MB` at `S=8, k=3`)**.
   - Fix `fixed` to include `2 x 439,603,532 B` replicated F32 (`+1.38 ms/round`), add `P`'s TP3 collectives, and separate batched `P` draft passes from KV-write-only committed catch-up (per `nemochonk.cpp`).
3. **Close A37's runtime boundary contracts in Track 4 design (`Should Fix` before coding; optional Lean follow-up):**
   - Enforce `sharded_softmax_prob`-identical float32 scaling (`float scaled = logit * inv_t`), matching `double` host normalization for both `p` and `q`, fail-closed checks on `q(x) <= 0` / `qd > 1.0` / `residual_mass <= 0.0` (never silently returning token `0`), and `0 FP64` in GPU kernels.
   - Enforce Stage-1 ascending block-ID tie-breaking, `-0.0 -> +0.0` canonicalization, and `NaN` fail-closed rejection in Flash 2049-block shortlist kernels.
   - Optionally extend `HaloMeshFlash2049AndA35.lean` to parameterize `Pages` over arbitrary `P : ℕ`, prove multi-step speculative chain + bonus induction, and parameterize `verify_lean.sh` CPU pinning (`${CPU_PIN:-1}`).
